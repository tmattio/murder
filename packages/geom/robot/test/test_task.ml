(*---------------------------------------------------------------------------
  Copyright (c) 2026 The geom authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(* Tests for Geom_robot.Task and Geom_robot.Ik.

   Two things are checked everywhere: that a residual means what it says — a
   signed distance, a power, an incidence — and that its analytic Jacobian is the
   derivative of that residual, by central differences. A task whose Jacobian
   disagrees with its own value is the failure mode this layer has to make
   impossible to ship. *)

open Nx
open Windtrap
module R = Geom_robot.Robot
module T = Geom_robot.Task
module Ik = Geom_robot.Ik
module Cga = Geom.Cga
module M = Geom.Motor

let f32 = float32
let q_of l = create f32 [| List.length l |] (Array.of_list l)
let arr x = to_array x
let item i x = Nx.item i x

let close_tensor ?(tol = 2e-3) a b =
  let a = arr (cast float64 a)
  and b = arr (cast float64 b) in
  Array.length a = Array.length b
  && Array.for_all2
       (fun x y ->
          Float.abs (x -. y)
          <= tol *. Float.max 1. (Float.max (Float.abs x) (Float.abs y)))
       a
       b

let equal_tensor ?msg ?(tol = 2e-3) expected actual =
  equal ?msg (Testable.make ~pp ~equal:(fun a b -> close_tensor ~tol a b)) expected actual

let equal_floats ?msg ?(eps = 1e-4) expected actual =
  equal ?msg (array (float eps)) expected (arr actual)

let bump n i h =
  let a = Array.make n 0. in
  a.(i) <- h;
  create f32 [| n |] a

(* The derivative of a residual, by central differences on its own value. *)
let fd_jacobian task q =
  let dof = (shape q).(0) in
  let dim = T.dim task in
  let h = 1e-3 in
  Array.init dof (fun i ->
    let plus = T.residual task Infix.(q + bump dof i h)
    and minus = T.residual task Infix.(q - bump dof i h) in
    Infix.((plus - minus) /$ (2. *. h)))
  |> Array.to_list
  |> List.map (fun column -> reshape [| dim; 1 |] column)
  |> fun columns -> concatenate ~axis:1 columns

let check_jacobian ?(tol = 2e-2) label task q =
  equal_tensor
    ~msg:(label ^ ": the Jacobian is the derivative")
    ~tol
    (T.jacobian task q)
    (fd_jacobian task q)

let arm = R.six_dof ()
let tool = R.frame arm "ee"

(* {1 Pose tasks} *)

let test_pose_task () =
  let q_goal = q_of [ 0.5; -0.4; 0.6; -0.8; 0.3; 0.7 ] in
  let target = R.pose arm ~frame:tool q_goal in
  let task = T.pose arm ~frame:tool ~target in
  equal ~msg:"six residuals" int 6 (T.dim task);
  (* The residual is the body-frame error, so it vanishes at the goal and equals
     log of the relative motion elsewhere. *)
  equal_tensor ~msg:"zero at the goal" (zeros f32 [| 6 |]) (T.residual task q_goal);
  let q = q_of [ 0.1; 0.2; -0.3; 0.4; 0.1; -0.2 ] in
  equal_tensor
    ~msg:"the residual is the relative log"
    (M.log (M.mul (M.inverse target) (R.pose arm ~frame:tool q)))
    (T.residual task q);
  (* The pose Jacobian is the body Jacobian, not the derivative of the
     logarithm: it is exact where the error vanishes and first-order accurate
     near it, which is what a Gauss-Newton step on a pose needs. Check it where
     that claim is testable, and check the exact statement — [J dq] is the
     right-trivialised derivative of the pose — in the model's own tests. *)
  let near = Infix.(q_goal + (q_of [ 1.; -1.; 0.7; 1.; -0.8; 0.5 ] *$ 0.01)) in
  equal
    ~msg:"a near solution has a small error"
    bool
    true
    (item [] (T.norm task near) < 5e-2);
  check_jacobian ~tol:0.15 "pose near the solution" task near;
  (* And the solver drives it home. *)
  let result = Ik.solve ~max_iter:60 task ~q in
  equal ~msg:"converged" bool true (item [] result.converged);
  equal ~msg:"iterations" bool true (result.iterations <= 20);
  equal ~msg:"residual" bool true (Float.abs (item [] result.residual) < 1e-5)

(* {1 Geometric tasks: one formula, six object pairs} *)

let plane z =
  Cga.plane ~normal:(create f32 [| 3 |] [| 0.; 0.; 1. |]) ~offset:(Nx.scalar f32 z)

let tool_point q = arr (M.translation (R.pose arm ~frame:tool q))

let test_point_on_plane () =
  let task =
    T.primitive arm ~frame:tool ~reference:(Cga.point3 0. 0. 0.) ~target:(plane 1.2)
  in
  equal ~msg:"a point on a plane is one residual" int 1 (T.dim task);
  let q = q_of [ 0.2; -0.5; 0.4; -0.7; 0.2; 0.5 ] in
  let height = (tool_point q).(2) in
  equal_tensor
    ~msg:"the residual is the signed distance"
    (create f32 [| 1 |] [| height -. 1.2 |])
    (T.residual task q);
  check_jacobian "point/plane" task q;
  let result = Ik.solve ~max_iter:100 task ~q in
  equal ~msg:"reached the plane" bool true (item [] result.converged);
  equal ~msg:"on the plane" (float 1e-4) 1.2 (tool_point result.q).(2)

let test_point_on_sphere () =
  (* The sphere is built through the tool point at this configuration, so the
     residual there is zero; the power is its value elsewhere. *)
  let q = q_of [ 0.3; -0.6; 0.5; -0.4; 0.2; 0.8 ] in
  let p = tool_point q in
  let centre = create f32 [| 3 |] [| 0.; 0.; 1. |] in
  let radius =
    Nx.scalar
      f32
      (Float.sqrt
         (((p.(0) -. 0.) ** 2.) +. ((p.(1) -. 0.) ** 2.) +. ((p.(2) -. 1.) ** 2.)))
  in
  let sphere = Cga.sphere ~center:centre ~radius in
  let task =
    T.primitive arm ~frame:tool ~reference:(Cga.point3 0. 0. 0.) ~target:sphere
  in
  equal ~msg:"a point on a sphere is one residual" int 1 (T.dim task);
  equal_tensor ~msg:"zero on the sphere" (zeros f32 [| 1 |]) (T.residual task q);
  check_jacobian "point/sphere" task (q_of [ 0.1; -0.2; 0.3; -0.1; 0.4; 0.2 ])

let test_point_on_line () =
  let q = q_of [ 0.25; -0.4; 0.35; -0.55; 0.15; 0.6 ] in
  let p = tool_point q in
  (* A line through the tool point, along a direction that is not axis-aligned. *)
  let dir = [| 0.3; -0.5; 0.8 |] in
  let at t =
    Cga.point3
      (p.(0) +. (t *. dir.(0)))
      (p.(1) +. (t *. dir.(1)))
      (p.(2) +. (t *. dir.(2)))
  in
  let line = Cga.line (at 0.) (at 1.) in
  let task = T.primitive arm ~frame:tool ~reference:(Cga.point3 0. 0. 0.) ~target:line in
  equal ~msg:"a point on a line is a grade-one residual" int 5 (T.dim task);
  equal_tensor ~msg:"zero on the line" (zeros f32 [| 5 |]) (T.residual task q);
  check_jacobian "point/line" task (q_of [ 0.4; -0.3; 0.2; -0.5; 0.3; 0.4 ])

let test_line_through_point () =
  (* The dual task: the tool's own line must pass through a fixed point. The
     reference is a line through the tool origin, so it is the moving object. *)
  let q = q_of [ 0.2; -0.3; 0.4; -0.5; 0.1; 0.6 ] in
  let line = Cga.line (Cga.point3 0. 0. 0.) (Cga.point3 0. 0. 1.) in
  let target = Cga.point3 0. 0. 2. in
  let task = T.primitive arm ~frame:tool ~reference:line ~target in
  equal ~msg:"a line through a point is a grade-one residual" int 5 (T.dim task);
  check_jacobian "line/point" task q

let test_weights_and_stack () =
  let q = q_of [ 0.2; -0.5; 0.4; -0.7; 0.2; 0.5 ] in
  let task =
    T.primitive arm ~frame:tool ~reference:(Cga.point3 0. 0. 0.) ~target:(plane 1.2)
  in
  let heavy = T.weight task [| 3. |] in
  equal_tensor
    ~msg:"weights scale the residual"
    Infix.(T.residual task q *$ 3.)
    (T.residual heavy q);
  equal_tensor
    ~msg:"weights scale the Jacobian"
    Infix.(T.jacobian task q *$ 3.)
    (T.jacobian heavy q);
  raises_match
    ~msg:"a wrong number of weights is rejected"
    (Exn.invalid_arg ~sub:"weight")
    (fun () -> ignore (T.weight task [| 1.; 2. |]));
  (* A pose task and a geometric one stack into one residual. *)
  let pose = T.pose arm ~frame:tool ~target:(R.pose arm ~frame:tool q) in
  let stacked = T.stack [ pose; task ] in
  equal ~msg:"dimensions add" int 7 (T.dim stacked);
  let expected = concatenate ~axis:0 [ T.residual pose q; T.residual task q ] in
  equal_tensor ~msg:"residuals concatenate" expected (T.residual stacked q);
  check_jacobian "stacked" stacked q;
  raises_match
    ~msg:"stacking different models is rejected"
    (Exn.invalid_arg ~sub:"different models")
    (fun () ->
       let other = R.planar2 () in
       let q2 = create f32 [| 2 |] [| 0.3; 0.4 |] in
       let other_task =
         T.pose
           other
           ~frame:(R.frame other "ee")
           ~target:(R.pose other ~frame:(R.frame other "ee") q2)
       in
       ignore (T.stack [ pose; other_task ]))

(* {1 Batching} *)

let test_batching () =
  let task =
    T.primitive arm ~frame:tool ~reference:(Cga.point3 0. 0. 0.) ~target:(plane 1.2)
  in
  let rows = [ [ 0.2; -0.5; 0.4; -0.7; 0.2; 0.5 ]; [ -0.3; 0.1; 0.6; 0.2; -0.4; 0.8 ] ] in
  let flat = List.concat rows in
  let batch = reshape [| 2; 6 |] (create f32 [| 12 |] (Array.of_list flat)) in
  let r = T.residual task batch
  and j = T.jacobian task batch in
  equal ~msg:"residual shape" (array int) [| 2; 1 |] (shape r);
  equal ~msg:"Jacobian shape" (array int) [| 2; 1; 6 |] (shape j);
  List.iteri
    (fun i row ->
       let q = q_of row in
       equal_tensor
         ~msg:(Printf.sprintf "row %d of the residual" i)
         (T.residual task q)
         (slice [ I i ] r);
       equal_tensor
         ~msg:(Printf.sprintf "row %d of the Jacobian" i)
         (T.jacobian task q)
         (slice [ I i ] j))
    rows

(* {1 The solver} *)

let test_solver () =
  let q_goal = q_of [ 0.5; -0.4; 0.6; -0.8; 0.3; 0.7 ] in
  let target = R.pose arm ~frame:tool q_goal in
  let task = T.pose arm ~frame:tool ~target in
  (* Limits hold the solution where they say. *)
  let lo = full f32 [| 6 |] (-0.1)
  and hi = full f32 [| 6 |] 0.1 in
  let result =
    Ik.solve ~max_iter:30 ~lower:lo ~upper:hi task ~q:(q_of [ 0.; 0.; 0.; 0.; 0.; 0. ])
  in
  let bounded = arr result.q in
  equal
    ~msg:"every coordinate stays within the limits"
    bool
    true
    (Array.for_all (fun x -> x >= -0.1001 && x <= 0.1001) bounded);
  equal
    ~msg:"and it does not converge, since the goal is outside them"
    bool
    false
    (item [] result.converged);
  (* The step limit bounds the per-iteration travel, so a long reach is walked,
     not jumped: the trust region is part of the policy. *)
  let small =
    Ik.solve ~max_iter:1 ~step_limit:0.05 task ~q:(q_of [ 0.; 0.; 0.; 0.; 0.; 0. ])
  in
  let travel = arr small.q in
  equal
    ~msg:"one step moves at most the step limit"
    bool
    true
    (Array.for_all (fun x -> Float.abs x <= 0.0501) travel);
  (* A batch of starts solves as a batch: shapes out, convergence per sample. *)
  let flat =
    List.concat [ [ 0.; 0.; 0.; 0.; 0.; 0. ]; [ 0.4; -0.3; 0.5; -0.6; 0.2; 0.6 ] ]
  in
  let starts = reshape [| 2; 6 |] (create f32 [| 12 |] (Array.of_list flat)) in
  let batched = Ik.solve ~max_iter:60 task ~q:starts in
  equal ~msg:"a batch keeps its shape" (array int) [| 2; 6 |] (shape batched.q);
  equal
    ~msg:"a batch converges per sample"
    (array bool)
    [| true; true |]
    (arr batched.converged)

(* Another device set *)

(* A set of the host's devices, computed by the same kernels as the host, so a
   value computed there is the host's, bit for bit. An operation that met a
   constant left on the host would raise. *)
let test_device_set () =
  let module D = (val Nx.devices (Nx.Devices.to_list Nx.Host.v)) in
  let on x = Nx.place D.on x in
  let m = R.six_dof () in
  let ee = R.frame m "ee" in
  let target = R.pose m ~frame:ee (q_of [ 0.5; -0.4; 0.6; -0.8; 0.3; 0.7 ]) in
  let q0 = q_of [ 0.3; -0.2; 0.4; -0.5; 0.1; 0.5 ] in
  let host = Ik.solve (T.pose m ~frame:ee ~target) ~q:q0 in
  let set = Ik.solve (T.pose m ~frame:ee ~target:(on target)) ~q:(on q0) in
  equal ~msg:"iterations" int host.iterations set.iterations;
  equal ~msg:"the solution" (array float_exact) (arr host.q) (arr set.q);
  equal ~msg:"the residual" (array float_exact) (arr host.residual) (arr set.residual)

let test_align_avoidance_posture_and_point_pair () =
  (* 1. [Task.align] on two points gives a full-rank 5-residual and converges
     quadratically in [Ik.solve]. *)
  let q_goal = q_of [ 0.4; -0.5; 0.3; -0.6; 0.2; 0.4 ] in
  let p_goal = tool_point q_goal in
  let target_pt = Cga.point3 p_goal.(0) p_goal.(1) p_goal.(2) in
  let align_pt =
    T.align arm ~frame:tool ~reference:(Cga.point3 0. 0. 0.) ~target:target_pt
  in
  equal ~msg:"align point dim is 5" int 5 (T.dim align_pt);
  equal_tensor
    ~msg:"align vanishes at goal"
    (zeros f32 [| 5 |])
    (T.residual align_pt q_goal);
  let q0 = q_of [ 0.1; -0.2; 0.1; -0.3; 0.0; 0.1 ] in
  check_jacobian "align point" align_pt q0;
  let solved_pt = Ik.solve ~max_iter:40 align_pt ~q:q0 in
  equal ~msg:"align point converged" bool true (item [] solved_pt.converged);
  equal_floats
    ~msg:"align reached 3D point"
    ~eps:1e-4
    p_goal
    (create f32 [| 3 |] (tool_point solved_pt.q));
  raises_match
    ~msg:"align rejects mismatched grades"
    (Exn.invalid_arg ~sub:"grade")
    (fun () ->
       ignore
         (T.align
            arm
            ~frame:tool
            ~reference:(Cga.point3 0. 0. 0.)
            ~target:(Cga.line (Cga.point3 0. 0. 0.) (Cga.point3 0. 0. 1.))));
  (* 2. [Task.sphere_avoidance] is positive inside, zero outside, and pushes the
     tool outside [radius + margin]. *)
  let p0 = tool_point q0 in
  let obs =
    Cga.sphere
      ~center:(create f32 [| 3 |] [| p0.(0) +. 0.03; p0.(1); p0.(2) |])
      ~radius:(Nx.scalar f32 0.08)
  in
  let avoid = T.sphere_avoidance ~margin:0.02 arm ~frame:tool ~sphere:obs in
  equal ~msg:"sphere_avoidance dim is 1" int 1 (T.dim avoid);
  equal
    ~msg:"positive inside safety shell"
    bool
    true
    (item [ 0 ] (T.residual avoid q0) > 0.);
  check_jacobian "sphere_avoidance inside" avoid q0;
  let q_far = q_of [ -1.2; 0.8; -0.4; 0.5; 0.1; 0.2 ] in
  equal_tensor
    ~msg:"zero outside safety shell"
    (zeros f32 [| 1 |])
    (T.residual avoid q_far);
  equal_tensor
    ~msg:"zero Jacobian outside safety shell"
    (zeros f32 [| 1; 6 |])
    (T.jacobian avoid q_far);
  (* 3. [Task.posture] has identity Jacobian and resolves redundancy when stacked. *)
  let post = T.posture arm ~target:q_goal in
  equal ~msg:"posture dim is dof" int 6 (T.dim post);
  check_jacobian "posture" post q0;
  let reg = T.stack [ align_pt; T.scale post 0.05 ] in
  check_jacobian "stacked align + posture" reg q0;
  (* 4. [Task.point_pair] across a two-branch Y-tree drives both fingertips to
     their ordered endpoints via one outer-product residual. *)
  let ytree =
    match
      R.create
        ~links:[ "root"; "trunk"; "l1"; "l2"; "r1"; "r2" ]
        ~joints:
          [ { name = "trunk_z"
            ; kind = R.Revolute (0., 0., 1.)
            ; parent = "root"
            ; child = "trunk"
            ; origin = M.one
            ; limits = None
            }
          ; { name = "l_y"
            ; kind = R.Revolute (0., 1., 0.)
            ; parent = "trunk"
            ; child = "l1"
            ; origin = M.translate3 0.1 0.08 0.
            ; limits = None
            }
          ; { name = "l_z"
            ; kind = R.Revolute (0., 0., 1.)
            ; parent = "l1"
            ; child = "l2"
            ; origin = M.translate3 0.15 0. 0.
            ; limits = None
            }
          ; { name = "r_y"
            ; kind = R.Revolute (0., 1., 0.)
            ; parent = "trunk"
            ; child = "r1"
            ; origin = M.translate3 0.1 (-0.08) 0.
            ; limits = None
            }
          ; { name = "r_z"
            ; kind = R.Revolute (0., 0., 1.)
            ; parent = "r1"
            ; child = "r2"
            ; origin = M.translate3 0.15 0. 0.
            ; limits = None
            }
          ]
        ~frames:
          [ { name = "tip_a"; link = "l2"; pose = M.translate3 0.12 0. 0. }
          ; { name = "tip_b"; link = "r2"; pose = M.translate3 0.12 0. 0. }
          ]
        ()
    with
    | Ok t -> t
    | Error msg -> failwith msg
  in
  let fa = R.frame ytree "tip_a"
  and fb = R.frame ytree "tip_b" in
  let q_pinch_goal = q_of [ 0.25; -0.35; -0.30; -0.25; 0.35 ] in
  let ya = Cga.apply_motor (R.pose ytree ~frame:fa q_pinch_goal) Cga.e0 in
  let yb = Cga.apply_motor (R.pose ytree ~frame:fb q_pinch_goal) Cga.e0 in
  let target_pair = Infix.(Cga.point_pair ya yb *$ 2.7) in
  let pp_task = T.point_pair ytree ~frame_a:fa ~frame_b:fb ~target:target_pair in
  equal ~msg:"point_pair dim is 10" int 10 (T.dim pp_task);
  equal_tensor
    ~msg:"point_pair vanishes at goal even for scaled target blade"
    (zeros f32 [| 10 |])
    (T.residual pp_task q_pinch_goal);
  let q_pinch_start = q_of [ 0.0; -0.1; 0.05; -0.1; -0.05 ] in
  check_jacobian "two-branch point_pair" pp_task q_pinch_start;
  let solved_pp = Ik.solve ~max_iter:60 pp_task ~q:q_pinch_start in
  equal ~msg:"two-branch point_pair converged" bool true (item [] solved_pp.converged);
  let xa_end = Cga.apply_motor (R.pose ytree ~frame:fa solved_pp.q) Cga.e0 in
  let xb_end = Cga.apply_motor (R.pose ytree ~frame:fb solved_pp.q) Cga.e0 in
  equal
    ~msg:"tip_a reached first point"
    bool
    true
    (item [] (Cga.distance xa_end ya) < 5e-4);
  equal
    ~msg:"tip_b reached second point"
    bool
    true
    (item [] (Cga.distance xb_end yb) < 5e-4)

let () =
  exit
    (run
       "geom robot tasks"
       [ group "pose" [ test "the residual and its derivative" test_pose_task ]
       ; group
           "geometry"
           [ test "a point on a plane" test_point_on_plane
           ; test "a point on a sphere" test_point_on_sphere
           ; test "a point on a line" test_point_on_line
           ; test "a line through a point" test_line_through_point
           ; test "weights and stacking" test_weights_and_stack
           ; test
               "align, sphere avoidance, posture and two-branch point pairs"
               test_align_avoidance_posture_and_point_pair
           ]
       ; group "batching" [ test "a batch of configurations" test_batching ]
       ; group "solver" [ test "limits, the step limit, and batches" test_solver ]
       ; group "device sets" [ test "a set besides the host" test_device_set ]
       ])
