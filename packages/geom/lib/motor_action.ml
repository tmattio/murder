(*---------------------------------------------------------------------------
  Copyright (c) 2026 The geom authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

open Nx

let first_half = Pattern.v "b c, b j, c j k -> b k | c j"
let second_half = Pattern.v "b j, b c, j c k -> b k | j c"

type tables =
  { size : int
  ; left : host float32_t (* row [c, j] is motor coefficient [c] times blade [j] *)
  ; right : host float32_t (* row [j, c] is blade [j] times the reverse of [c] *)
  }

let tables (module A : Algebra.ALGEBRA with type kind = float32_elt) embedding =
  let blades = eye float32 A.size in
  let reversed = A.reverse embedding in
  { size = A.size
  ; left = A.gp (unsqueeze ~axes:[ 1 ] embedding) blades
  ; right = A.gp (unsqueeze ~axes:[ 1 ] blades) reversed
  }

let apply { size; left; right } m x =
  let batch_of t = Array.sub (shape t) 0 (ndim t - 1) in
  let batch = broadcast_shapes [ batch_of m; batch_of x ] in
  let elements = Array.fold_left ( * ) 1 batch in
  (* The last axis is never stretched: one of the wrong extent fails to reshape. *)
  let rows k t =
    let stretched = broadcast_to (Array.append batch [| dim (-1) t |]) t in
    reshape [| elements; k |] stretched
  in
  let m = rows 8 m in
  let at t = place (beside m) t in
  let mx = einsum first_half [ m; rows size x; at left ] in
  reshape (Array.append batch [| size |]) (einsum second_half [ mx; m; at right ])
