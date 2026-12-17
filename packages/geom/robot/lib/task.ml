(*---------------------------------------------------------------------------
  Copyright (c) 2026 The geom authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Geom
open Nx
module R = Robot
module M = Motor

type 'd t =
  { model : R.t
  ; dim : int
  ; label : string
  ; residual : 'd R.q -> 'd Nx.float32_t
  ; jacobian : 'd R.q -> 'd Nx.float32_t
  }

let model t = t.model
let dim t = t.dim
let label t = t.label
let prod a = Array.fold_left ( * ) 1 a

let batch_shape x =
  let s = shape x in
  Array.sub s 0 (Array.length s - 1)

(* {2 Objects and blades} *)

(* Objects are grade-pure: the grade is the grade of the largest coefficient.
   Reading it from the value is a host-side decision made once, at construction,
   never inside a residual. *)
let grade_of o =
  let a = to_array (Nx.abs o) in
  let index = ref 0
  and top = ref (-1.) in
  Array.iteri
    (fun i v ->
       if v > !top
       then (
         top := v;
         index := i))
    a;
  Blade.grade (Blade.of_int (!index mod Cga.size))

let blades_of_grade grade =
  Array.to_list (Blade.all Cga.n)
  |> List.filter (fun b -> Blade.grade b = grade)
  |> Array.of_list

let mask_of blades =
  create
    int64
    [| Array.length blades |]
    (Array.map (fun b -> Int64.of_int (Blade.to_int b)) blades)

let gather mask x = take ~axis:(-1) (place (beside x) mask) x

(* [swap_last_two x] exchanges the last two axes: the motion Jacobian keeps the
   eight motor coefficients on the second-to-last axis, and [Cga.of_motor] wants
   them last. *)
let swap_last_two x =
  let r = Array.length (shape x) in
  let axes = List.init r Fun.id in
  let axes =
    List.mapi
      (fun i a -> if i = r - 2 then r - 1 else if i = r - 1 then r - 2 else a)
      axes
  in
  transpose ~axes x

let first_unbatched o =
  let bsz = prod (batch_shape o) in
  slice [ I 0 ] (reshape [| bsz; Cga.size |] o)

let normalize_object o =
  let sample = first_unbatched o in
  if item [] (Cga.is_point sample)
  then Cga.normalize_point o
  else (
    match grade_of sample with
    | 1 ->
      if item [] (Cga.is_flat sample)
      then Cga.normalize_plane o
      else Cga.normalize_sphere o
    | _ ->
      let n = Cga.norm sample in
      if item [] n > 1e-6 then Cga.normalize o else o)

let normalize_for_align o =
  let sample = first_unbatched o in
  if grade_of sample = 2 && item [] (Cga.norm2 sample) < -1e-7
  then (
    let y1, y2 = Cga.point_pair_points o in
    Cga.point_pair y1 y2)
  else normalize_object o

let moved_object model ~frame ~reference q =
  let batch = batch_shape q in
  let ref_q =
    broadcast_to (Array.append batch [| Cga.size |]) (place (beside q) reference)
  in
  Cga.apply_motor (R.pose model ~frame q) ref_q

let moved_and_derivative model ~frame ~reference q =
  let size = Cga.size in
  let batch = batch_shape q in
  let bsz = prod batch in
  let dof = R.dof model in
  let ref_q = broadcast_to (Array.append batch [| size |]) (place (beside q) reference) in
  let motion = R.pose model ~frame q in
  let dm = R.motion_jacobian model ~frame q in
  let md = Cga.of_motor motion in
  let rev_md = Cga.reverse md in
  let moved = Cga.gp (Cga.gp md ref_q) rev_md in
  let x3 = reshape [| bsz; 1; size |] ref_q in
  let dm3 = reshape [| bsz; dof; size |] (Cga.of_motor (swap_last_two dm)) in
  let md3 = reshape [| bsz; 1; size |] md in
  let rev3 = reshape [| bsz; 1; size |] rev_md in
  (* d/dq (M X M~) = dM X M~ + M X dM~: one column per coordinate. *)
  let term1 = Cga.gp (Cga.gp dm3 x3) rev3 in
  let term2 = Cga.gp md3 (Cga.gp x3 (Cga.reverse dm3)) in
  moved, Infix.(term1 + term2)

let pack_jacobian ~mask ~batch ~bsz ~dof ~dim de =
  let rows = gather mask (reshape [| bsz * dof; Cga.size |] de) in
  let rows = reshape [| bsz; dof; dim |] rows in
  reshape (Array.append batch [| dim; dof |]) (transpose ~axes:[ 0; 2; 1 ] rows)

(* {2 Pose tasks}

   The residual is the logarithm of the pose error and the Jacobian is the body
   Jacobian of the frame. That pair is the standard geometric linearisation: a
   joint step [dq] changes the body twist by [J dq], and the error is the twist
   that cancels the pose error. It is exact at the solution and first-order
   accurate away from it, which makes the iteration Gauss-Newton on the pose;
   the derivative of the logarithm itself would need [d log_E] and is not what
   this returns. *)

let pose model ~frame ~target =
  { model
  ; dim = 6
  ; label = "pose"
  ; residual = (fun q -> M.log (M.mul (M.inverse target) (R.pose model ~frame q)))
  ; jacobian = (fun q -> R.jacobian ~space:`Body model ~frame q)
  }

(* {2 Geometric tasks} *)

let primitive ?(normalize = true) model ~frame ~reference ~target =
  let reference = if normalize then normalize_object reference else reference in
  let target = if normalize then normalize_object target else target in
  let grade_ref = grade_of reference
  and grade_target = grade_of target in
  (* The left contraction [a ⌋ b] is the grade [grade b - grade a] part of [a b],
     and vanishes when [a] is the higher-grade factor; so the lower-grade object
     goes on the left. Only the [moved] slot depends on [q], so the same
     slotting gives the derivative. *)
  let moved_first = grade_ref <= grade_target in
  let blades = blades_of_grade (Int.abs (grade_ref - grade_target)) in
  let dim = Array.length blades in
  let mask = mask_of blades in
  let size = Cga.size in
  { model
  ; dim
  ; label = Printf.sprintf "primitive (%d/%d)" grade_ref grade_target
  ; residual =
      (fun q ->
        let batch = batch_shape q in
        let bsz = prod batch in
        let moved = moved_object model ~frame ~reference q in
        let tgt = place (beside q) target in
        let e = if moved_first then Cga.inner moved tgt else Cga.inner tgt moved in
        let rows = gather mask (reshape [| bsz; size |] e) in
        reshape (Array.append batch [| dim |]) rows)
  ; jacobian =
      (fun q ->
        let batch = batch_shape q in
        let bsz = prod batch in
        let dof = R.dof model in
        let _, dy = moved_and_derivative model ~frame ~reference q in
        let tgt =
          let t =
            broadcast_to (Array.append batch [| size |]) (place (beside q) target)
          in
          reshape [| bsz; 1; size |] t
        in
        let de = if moved_first then Cga.inner dy tgt else Cga.inner tgt dy in
        pack_jacobian ~mask ~batch ~bsz ~dof ~dim de)
  }

let align ?(normalize = true) model ~frame ~reference ~target =
  let grade_ref = grade_of reference
  and grade_target = grade_of target in
  if grade_ref <> grade_target
  then
    invalid_arg
      (Printf.sprintf
         "Task.align: reference has grade %d, target has grade %d"
         grade_ref
         grade_target);
  let reference = if normalize then normalize_for_align reference else reference in
  let target = if normalize then normalize_for_align target else target in
  let blades = blades_of_grade grade_target in
  let dim = Array.length blades in
  let mask = mask_of blades in
  { model
  ; dim
  ; label = Printf.sprintf "align (grade %d)" grade_target
  ; residual =
      (fun q ->
        let batch = batch_shape q in
        let bsz = prod batch in
        let moved = moved_object model ~frame ~reference q in
        let tgt =
          broadcast_to (Array.append batch [| Cga.size |]) (place (beside q) target)
        in
        let rows = gather mask (reshape [| bsz; Cga.size |] Infix.(moved - tgt)) in
        reshape (Array.append batch [| dim |]) rows)
  ; jacobian =
      (fun q ->
        let batch = batch_shape q in
        let bsz = prod batch in
        let dof = R.dof model in
        let _, dy = moved_and_derivative model ~frame ~reference q in
        pack_jacobian ~mask ~batch ~bsz ~dof ~dim dy)
  }

let point_pair ?(normalize = true) ?point_a ?point_b model ~frame_a ~frame_b ~target =
  let origin () = place (beside target) Cga.e0 in
  let pa = Option.value point_a ~default:(origin ()) in
  let pb = Option.value point_b ~default:(origin ()) in
  let pa = if normalize then Cga.normalize_point pa else pa in
  let pb = if normalize then Cga.normalize_point pb else pb in
  let target =
    if normalize
    then (
      let y1, y2 = Cga.point_pair_points target in
      Cga.point_pair y1 y2)
    else target
  in
  let blades = blades_of_grade 2 in
  let dim = Array.length blades in
  let mask = mask_of blades in
  { model
  ; dim
  ; label = "point_pair"
  ; residual =
      (fun q ->
        let batch = batch_shape q in
        let bsz = prod batch in
        let xa = moved_object model ~frame:frame_a ~reference:pa q in
        let xb = moved_object model ~frame:frame_b ~reference:pb q in
        let tgt =
          broadcast_to (Array.append batch [| Cga.size |]) (place (beside q) target)
        in
        let diff = Infix.(Cga.op xa xb - tgt) in
        let rows = gather mask (reshape [| bsz; Cga.size |] diff) in
        reshape (Array.append batch [| dim |]) rows)
  ; jacobian =
      (fun q ->
        let batch = batch_shape q in
        let bsz = prod batch in
        let dof = R.dof model in
        let xa, dxa = moved_and_derivative model ~frame:frame_a ~reference:pa q in
        let xb, dxb = moved_and_derivative model ~frame:frame_b ~reference:pb q in
        let xa3 = reshape [| bsz; 1; Cga.size |] xa in
        let xb3 = reshape [| bsz; 1; Cga.size |] xb in
        let de = Infix.(Cga.op dxa xb3 + Cga.op xa3 dxb) in
        pack_jacobian ~mask ~batch ~bsz ~dof ~dim de)
  }

let sphere_avoidance ?(margin = 0.) ?point model ~frame ~sphere =
  let pt =
    match point with
    | Some p -> Cga.normalize_point p
    | None -> place (beside sphere) Cga.e0
  in
  let s_norm = Cga.normalize_sphere sphere in
  let s_safe =
    if Float.equal margin 0.
    then s_norm
    else (
      let center = Cga.sphere_center s_norm in
      let r2 = Cga.sphere_radius2 s_norm in
      let pos = greater_s r2 0. in
      let r = where pos (Nx.sqrt (where pos r2 (ones_like r2))) (zeros_like r2) in
      let radius = Infix.(r + Nx.scalar_like r margin) in
      Cga.sphere_of_point ~center ~radius)
  in
  let scalar_mask = mask_of [| Blade.of_int 0 |] in
  { model
  ; dim = 1
  ; label = "sphere_avoidance"
  ; residual =
      (fun q ->
        let batch = batch_shape q in
        let bsz = prod batch in
        let x = moved_object model ~frame ~reference:pt q in
        let s =
          broadcast_to (Array.append batch [| Cga.size |]) (place (beside q) s_safe)
        in
        let u = gather scalar_mask (reshape [| bsz; Cga.size |] (Cga.inner x s)) in
        let u = reshape (Array.append batch [| 1 |]) u in
        Nx.maximum (zeros_like u) u)
  ; jacobian =
      (fun q ->
        let batch = batch_shape q in
        let bsz = prod batch in
        let dof = R.dof model in
        let x, dx = moved_and_derivative model ~frame ~reference:pt q in
        let s_vec =
          broadcast_to (Array.append batch [| Cga.size |]) (place (beside q) s_safe)
        in
        let u = gather scalar_mask (reshape [| bsz; Cga.size |] (Cga.inner x s_vec)) in
        let active = greater_s (reshape (Array.append batch [| 1; 1 |]) u) 0. in
        let s3 = reshape [| bsz; 1; Cga.size |] s_vec in
        let du =
          pack_jacobian ~mask:scalar_mask ~batch ~bsz ~dof ~dim:1 (Cga.inner dx s3)
        in
        where (broadcast_to (shape du) active) du (zeros_like du))
  }

let posture model ~target =
  let dof = R.dof model in
  let eye = Nx.eye float32 dof in
  { model
  ; dim = dof
  ; label = "posture"
  ; residual =
      (fun q ->
        let batch = batch_shape q in
        let tgt = broadcast_to (Array.append batch [| dof |]) (place (beside q) target) in
        Infix.(q - tgt))
  ; jacobian =
      (fun q ->
        let batch = batch_shape q in
        broadcast_to (Array.append batch [| dof; dof |]) (place (beside q) eye))
  }

(* {2 Custom tasks} *)

let custom ?(label = "custom") model ~dim ~residual ~jacobian =
  { model; dim; label; residual; jacobian }

(* {2 Combining} *)

let weight t w =
  if Array.length w <> dim t
  then
    invalid_arg
      (Printf.sprintf
         "Task.weight: %d weights for a residual of length %d"
         (Array.length w)
         (dim t));
  let vector = create float32 [| Array.length w |] w in
  let rows = reshape [| Array.length w; 1 |] vector in
  { t with
    residual = (fun q -> Infix.(t.residual q * place (beside q) vector))
  ; jacobian = (fun q -> Infix.(t.jacobian q * place (beside q) rows))
  }

let scale t s = weight t (Array.make (dim t) s)

let stack ts =
  match ts with
  | [] -> invalid_arg "Task.stack: no tasks"
  | first :: _ ->
    let model = model first in
    List.iter
      (fun t ->
         if not (t.model == model)
         then invalid_arg "Task.stack: the tasks belong to different models")
      ts;
    let dim = List.fold_left (fun n t -> n + dim t) 0 ts in
    { model
    ; dim
    ; label = String.concat " + " (List.map label ts)
    ; residual = (fun q -> concatenate ~axis:(-1) (List.map (fun t -> t.residual q) ts))
    ; jacobian = (fun q -> concatenate ~axis:(-2) (List.map (fun t -> t.jacobian q) ts))
    }

(* {2 Evaluating} *)

let residual t q = t.residual q
let jacobian t q = t.jacobian q

let squared t q =
  sum ~axes:[ Array.length (shape q) - 1 ] Infix.(t.residual q * t.residual q)

let norm t q =
  let r = t.residual q in
  Nx.sqrt (sum ~axes:[ Array.length (shape r) - 1 ] Infix.(r * r))

let pp ppf t =
  Format.fprintf
    ppf
    "@[<hov 1>task %s, %d residual%s, %d coordinates@]"
    t.label
    t.dim
    (if t.dim = 1 then "" else "s")
    (R.dof t.model)
