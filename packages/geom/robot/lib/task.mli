(*---------------------------------------------------------------------------
  Copyright (c) 2026 The geom authors. All rights reserved.
  SPDX-License-Identifier: ISC
  ---------------------------------------------------------------------------*)

(** Task residuals.

    A task is a map from a configuration to a residual vector and its
    derivative: the value a solver consumes and the value a paper plots. Nothing
    here reduces a task to a scalar or hides it inside a solver — {!Geom_robot.Ik}
    is one consumer, and a learnt model or a QP is another.

    {2:families Two families}

    - {b Pose tasks} ({!pose}): the residual is the Lie-algebra error
      [log (M_target^-1 M(q))], six numbers, expressed in the frame's body
      coordinates. It pairs with the {e body} Jacobian, which is what
      {!Robot.jacobian} gives with [`Body], and the pairing is
      enforced here rather than left to the caller.
    - {b Geometric tasks} ({!primitive}): a reference object attached to a frame,
      carried by the motion, contracted with a target object, and compacted to
      the blades that can be nonzero. A point on a plane is one residual; a point
      on a circle is five; a tool line through a point is three. The same code
      covers point, line, plane, circle, sphere and point pair, which is the
      whole point of doing this in a geometric algebra.

    {2:incidence Representation, and why this is a contraction}

    [geom] stores objects in their lower-grade representative — points, spheres
    and planes are grade 1, lines, circles and point pairs grade 2 — and
    incidence there is the contraction [X dot O = 0]. GAFRO stores the same
    objects in the outer-product nullspace and writes the error as
    [X_d and M X M~]; that is the same constraint in the other representation,
    and for the lower-grade one the contraction is the operator that vanishes
    exactly on the object. So a task here is

    {[
     E(q) = X_d dot (M(q) X M(q)~)
    ]}

    with the contraction taken in the order that keeps its grade — the
    lower-grade factor on the left, since [a dot b] vanishes above it — then
    compacted. A point on a plane gives
    the signed distance, a point on a sphere the power; the redundancy of the
    line and circle cases is the price of one formula, and the per-row
    {!weight} is how it is managed.

    {2:batch Batching}

    Every task maps [q] of shape [batch_shape @ [|dof|]] to a residual of shape
    [batch_shape @ [|dim|]] and a Jacobian of shape
    [batch_shape @ [|dim; dof|]], so a batch of targets is a tensor, not a loop.
    The closures a {!custom} task installs must do the same. *)

(** {1:types Types} *)

(** The type for tasks. A task holds the model it belongs to, the dimension of
    its residual and the two maps that produce it. Its targets, and the
    configurations it maps, lie on the device set ['d]. *)
type 'd t

(** [model t] is the model [t] is defined on. *)
val model : 'd t -> Robot.t

(** [dim t] is the length of the residual vector. *)
val dim : 'd t -> int

(** [label t] names the task for printing and error messages. *)
val label : 'd t -> string

(** {1:constructors Constructors} *)

(** [pose model ~frame ~target] is the pose task: drive the named frame onto
    [target]. The residual is [log (target^-1 M(q))] — six numbers in the
    frame's body coordinates — and the Jacobian is that frame's body Jacobian
    (see {!jacobian}). It is the same convention on both sides: a step [dq]
    changes the body twist by [J dq], and the error is the body twist that
    cancels the error. *)
val pose : Robot.t -> frame:Robot.frame -> target:'d Geom.Motor.t -> 'd t

(** [primitive model ~frame ~reference ~target] is the geometric task: the
    object [reference], attached to the named frame and carried by its motion,
    is contracted with [target], and the blades that can be nonzero become the
    residual.

    Both objects are normalized at construction ([?normalize] defaults to [true])
    so that the residual does not depend on the representative's scale: points
    by {!Geom.Cga.normalize_point}, planes by {!Geom.Cga.normalize_plane},
    spheres by {!Geom.Cga.normalize_sphere}, and lines, circles and point pairs
    by their Clifford magnitude.

    The useful pairs are the point-to-object tasks — a point on a plane, a
    sphere, a line or a circle, or on one of two points — and the dual ones where
    the moving object is the line (a tool axis through a point) or the plane. *)
val primitive
  :  ?normalize:bool
  -> Robot.t
  -> frame:Robot.frame
  -> reference:'d Geom.Cga.t
  -> target:'d Geom.Cga.t
  -> 'd t

(** [align ?normalize model ~frame ~reference ~target] drives the grade-pure
    blade [reference], attached to [frame], onto [target] of the same grade [k]
    by subtracting their conformal representatives directly:

    {[
     E(q) = (M(q) reference M(q)~ - target)_(grade k)
    ]}

    compacted to the [binom(5, k)] blades of grade [k] ([5] for points, spheres
    and planes; [10] for lines, circles and point pairs). Unlike {!primitive} on
    two points — whose contraction [-d^2 / 2] is quadratic and has vanishing
    Jacobian at coincidence — {!align} on two points is linear in [x(q) - y] at
    the goal, giving a full-rank Jacobian and quadratic Gauss-Newton
    convergence. Both objects are normalized as in {!primitive} when
    [?normalize] is [true] (the default), except that hyperbolic point pairs keep
    their canonical outer-product scale [Y_1 and Y_2].

    Raises [Invalid_argument] if [reference] and [target] do not have the same
    grade. *)
val align
  :  ?normalize:bool
  -> Robot.t
  -> frame:Robot.frame
  -> reference:'d Geom.Cga.t
  -> target:'d Geom.Cga.t
  -> 'd t

(** [point_pair ?normalize ?point_a ?point_b model ~frame_a ~frame_b ~target] is
    the cooperative two-branch outer-product task: carry [point_a] (defaulting
    to [frame_a]'s origin {!Geom.Cga.e0}) by [frame_a] and [point_b] (defaulting
    to [frame_b]'s origin) by [frame_b], wedge them into the direct point pair
    [X_a(q) and X_b(q)], and subtract [target = Y_1 and Y_2] across the ten
    grade-2 blades. Because a 2D hyperbolic plane in [R^(4,1)] cuts the
    normalised null paraboloid in exactly two points, vanishing of this
    10-component residual uniquely locks [X_a(q) = Y_1] and [X_b(q) = Y_2] in
    orientation order. Its analytic Jacobian applies the Leibniz rule
    [dX_a and X_b + X_a and dX_b] across both branches of the kinematic tree. *)
val point_pair
  :  ?normalize:bool
  -> ?point_a:'d Geom.Cga.t
  -> ?point_b:'d Geom.Cga.t
  -> Robot.t
  -> frame_a:Robot.frame
  -> frame_b:Robot.frame
  -> target:'d Geom.Cga.t
  -> 'd t

(** [sphere_avoidance ?margin ?point model ~frame ~sphere] is the one-sided
    spherical obstacle barrier (dimension [1]): carry [point] (defaulting to
    [frame]'s origin {!Geom.Cga.e0}) into the world and evaluate

    {[
     max (0, X_frame(q) dot S_safe)
    ]}

    where [S_safe] is [sphere] normalised and inflated radially by [?margin]
    (default [0.], in the model's length units). Because [X dot S = -(d^2 - r^2)/2]
    is positive strictly inside the sphere and negative outside, both the
    residual and its Jacobian vanish identically whenever [frame] is at least
    [r + margin] from the sphere's centre. *)
val sphere_avoidance
  :  ?margin:float
  -> ?point:'d Geom.Cga.t
  -> Robot.t
  -> frame:Robot.frame
  -> sphere:'d Geom.Cga.t
  -> 'd t

(** [posture model ~target] is the joint-space regulariser [q - target] of
    dimension [Robot.dof model], with identity Jacobian. Stack a scaled copy
    with a primary task to resolve kinematic redundancy toward a resting
    posture. *)
val posture : Robot.t -> target:'d Robot.q -> 'd t

(** [custom ?label model ~dim ~residual ~jacobian] is a task defined by its two
    maps, for the residuals this module does not know about. [residual q] must
    have shape [batch_shape @ [|dim|]] and [jacobian q] shape
    [batch_shape @ [|dim; dof|]], and the Jacobian must be the derivative of the
    residual: nothing here checks that. *)
val custom
  :  ?label:string
  -> Robot.t
  -> dim:int
  -> residual:('d Robot.q -> 'd Nx.float32_t)
  -> jacobian:('d Robot.q -> 'd Nx.float32_t)
  -> 'd t

(** {1:combining Combining} *)

(** [weight t w] scales row [i] of the residual and of the Jacobian by
    [w.(i)]: the per-component weight a geometric task needs, since its
    components have different units.

    Raises [Invalid_argument] if [Array.length w <> dim t]. *)
val weight : 'd t -> float array -> 'd t

(** [scale t s] is [weight t [| s; s; ... |]], the uniform version. *)
val scale : 'd t -> float -> 'd t

(** [stack ts] is the concatenation of the tasks' residual vectors, whose
    Jacobian stacks the same way. The tasks must share a model.

    Raises [Invalid_argument] if the list is empty or the models differ. *)
val stack : 'd t list -> 'd t

(** {1:evaluating Evaluating} *)

(** [residual t q] is the residual vector, of shape [batch_shape @ [|dim|]]. *)
val residual : 'd t -> 'd Robot.q -> 'd Nx.float32_t

(** [jacobian t q] is the Jacobian of the task, of shape
    [batch_shape @ [|dim; dof|]].

    For a {!primitive} task it is the exact derivative of {!residual}. For a
    {!pose} task it is the {e body Jacobian} of the frame: the linearisation of
    the pose error in the group, [M(q)^-1 dM/dq], rather than the derivative of
    its logarithm. The two agree to first order and coincide at the solution, so
    the iteration {!Geom_robot.Ik.iterate} builds from this pair is Gauss-Newton
    on the pose and converges quadratically; it is also the Jacobian every
    operational-space controller uses, because a joint step that changes the
    body twist by [J dq] is exactly what a task-space controller wants.

    The exact derivative of [log] would need the differential of the [SE(3)]
    logarithm, [d log_E]; that is a refinement, and it changes the step only
    where the error is already large, where a trust region dominates anyway. *)
val jacobian : 'd t -> 'd Robot.q -> 'd Nx.float32_t

(** [squared t q] is the sum of the squares of the residual, of shape
    [batch_shape]: the least-squares objective the residual defines, and the
    scalar a demo logs. *)
val squared : 'd t -> 'd Robot.q -> 'd Nx.float32_t

(** [norm t q] is its square root, of shape [batch_shape]. *)
val norm : 'd t -> 'd Robot.q -> 'd Nx.float32_t

(** [pp ppf t] prints the task: its label, its dimension and its model's
    coordinate count. *)
val pp : Format.formatter -> 'd t -> unit
