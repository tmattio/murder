(*---------------------------------------------------------------------------
  Copyright (c) 2026 The geom authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** The action of packed motors on the multivectors of an algebra.

    The action [m x tilde(m)] is linear in [x] and in each of the two motors, so it
    is two contractions with tables over the eight coefficients of a {!Motor}. *)

(** The type for the tables of the action in one algebra. *)
type tables

(** [tables (module A) embedding] is the tables of the action in [A], where row [c]
    of [embedding], of shape [[|8; A.size|]], is the multivector that the [c]-th
    coefficient of a motor stands for. *)
val tables
  :  (module Algebra.ALGEBRA with type kind = Nx.float32_elt)
  -> Nx.host Nx.float32_t
  -> tables

(** [apply t m x] is [m x tilde(m)]. Batch axes broadcast. *)
val apply : tables -> 'd Motor.t -> 'd Nx.float32_t -> 'd Nx.float32_t
