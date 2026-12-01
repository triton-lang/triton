Triton Semantics
================

Triton mostly follows the semantics of NumPy with minor exceptions. In this document, we go over some of the array computing features supported in Triton, and we cover the exceptions where Triton's semantics deviate from that NumPy.

Type Promotion
--------------

**Type Promotion** occurs when tensors of different data types are used in an operation. For binary operations associated to `dunder methods <https://docs.python.org/3/reference/datamodel.html#emulating-numeric-types>`_ and the ternary function ``tl.where`` on its last two arguments, Triton automatically converts the input tensors to a common data type following a hierarchy of kinds (sets of dtypes): ``{bool} < {integral dypes} < {floating point dtypes}``.

The algorithm is as follows:

1. **Kind** If one tensor is of a dtype of a higher kind, the other tensor is promoted to this dtype: ``(int32, bfloat16) -> bfloat16``

2. **Width** If both tensors are of dtypes of the same kind, and one of them is of a higher width, the other one is promoted to this dtype: ``(float32, float16) -> float32``

3. **Prefer float16** If both tensors are of the same width and signedness but different dtypes (``float16`` and ``bfloat16`` or different ``fp8`` types), they are both promoted to ``float16``. ``(float16, bfloat16) -> float16``

4. **Prefer unsigned** Otherwise (same width, different signedness), they are promoted to the unsigned dtype: ``(int32, uint32) -> uint32``

Division and modulo are an exception to the rules above: they do not exist natively for floating point dtypes narrower than ``float32``, so if either operand is a float (of any width), both operands are promoted to ``float32`` for these two operations. Integer division and modulo keep integer promotion.

The rules are a bit different when they involve a scalar. By scalar here we mean a numeric literal, a variable marked with `tl.constexpr` or a combination of these. These are represented by NumPy scalars and have types ``bool``, ``int`` and ``float``.

When an operation involves a tensor and a scalar:

1. If the scalar is of a kind lower or equal to the tensor, it does not participate in the promotion, and the remaining promotion rules are applied to the tensor's dtype: ``(uint8, int) -> uint8``

2. If the scalar is of a higher kind, we choose the lowest dtype in which it fits among ``int32`` < ``uint32`` < ``int64`` < ``uint64`` for ints and ``float32`` < ``float64`` for floats. Then, both the tensor and the scalar are promoted to this dtype: ``(int16, 4.0) -> float32``


``tl.float4e2m1x2`` and ``tl.float8e8m0fnu`` map to PyTorch's
``float4_e2m1fn_x2`` and ``float8_e8m0fnu`` dtypes. Both are floating-point types
occupying one byte; packed FP4 shapes and pointer offsets count pairs, with the
first value in the low nibble. Existing integer-byte representations remain
supported. These types do not participate in implicit type promotion.


Broadcasting
------------

**Broadcasting** allows operations on tensors of different shapes by automatically expanding their shapes to a compatible size without copying the data. This follows the following rules:

1. If one of the tensor shapes is shorter, pad it on the left with ones until both tensors have the same number of dimensions: ``((3, 4), (5, 3, 4)) -> ((1, 3, 4), (5, 3, 4))``

2. Two dimensions are compatible if they are equal, or if one of them is 1. A dimension of 1 will be expanded to match the dimension of the other tensor. ``((1, 3, 4), (5, 3, 4)) -> ((5, 3, 4), (5, 3, 4))``


Chained Comparisons
-------------------

Chained comparisons such as ``0 <= x <= 8`` compare each adjacent pair of operands and combine the results with elementwise logical AND. They support both scalar and tensor operands, using the usual type promotion and broadcasting rules for each comparison. Longer chains and mixed comparison operators are supported, for example ``0 <= x < y != 8``.

Operands are evaluated from left to right, and each operand is evaluated only once. As with Triton's ``and`` operator, a comparison that is false at compile time skips the remaining comparisons and operands. Runtime tensor comparisons do not short-circuit, including scalar tensors: later operands are still evaluated even when an earlier comparison is false. Use explicit control flow if later operations must be conditional on a runtime value.


Differences with NumPy
----------------------

**C rounding in integer division** Operators in Triton follow C semantics rather than Python semantics for efficiency. As such, ``int // int`` implements `rounding towards zero as in C <https://en.wikipedia.org/wiki/Modulo#In_programming_languages>`_ for integers of mixed signs, rather than rounding towards minus infinity as in Python. For the same reason, the modulus operator ``int % int`` (which is defined as ``a % b = a - b * (a // b)``) also follows C semantics rather than Python semantics.

Perhaps confusingly, ``tl.constexpr`` values follow Python semantics for division and modulo. This means constexpr mixed-sign computation will round to negative infinity instead of towards zero, and that assigning or promoting to a runtime value before doing the calculation may give a different rounding.

**Out-of-range float-to-integer casts** Casting a floating-point value to an integer type is only defined when the value, rounded towards zero, fits in the target type. If the value is out of range, or is NaN, the result is undefined: it may differ between the compiler and the interpreter (``TRITON_INTERPRET=1``), and across hardware backends and toolkit versions. For example, casting ``inf``, a large value such as ``510.0`` to ``int8``, or ``nan`` to an integer type does not produce a portable result. If you need a defined result, clamp the value into range (for example with ``tl.clamp``) and handle ``NaN`` explicitly before the cast.

**Variable scoping** A variable used after a ``for`` loop or an ``if`` statement must be assigned on *every* path through that block, unlike Python where a variable assigned inside a block remains visible afterwards. Triton does not model variables as being dynamically defined or undefined depending on control flow, so a variable that is only assigned inside the block is not considered defined once the block exits. This holds even when the block is guaranteed to execute, such as a ``range(0, 1)`` loop.

For example, the following raises ``NameError: 'value' is not defined`` because ``value`` is only bound inside the loop body:

.. code-block:: python

    @triton.jit
    def kernel(out_ptr):
        for _ in range(0, 1):
            value = 1.0
        tl.store(out_ptr, value)  # `value` is not defined here

Assign the variable before the block so that it is defined on all paths:

.. code-block:: python

    @triton.jit
    def kernel(out_ptr):
        value = 0.0
        for _ in range(0, 1):
            value = 1.0
        tl.store(out_ptr, value)


.. _cluster-fallback:

Preferred Cluster Fallback
--------------------------

On NVIDIA SM100 and newer, ``cluster_fallback=True`` lets CUDA split a
Triton or Gluon program into independently scheduled pairs of CTAs. This
can keep more SMs busy when the GPU has room for a pair but not a full
cluster. The flag defaults to ``False``.

.. code-block:: python

    kernel[grid](..., num_ctas=4, cluster_fallback=True)

Here the preferred cluster size is ``num_ctas=4`` and the fallback size is
``num_ctas=2``. In the same launch, CUDA can run some programs as a single
cluster of four CTAs and others as two pairs. The grid, program IDs, and
tensor layouts stay the same. Logical CTAs 2 and 3 still compute their
part of the tile, even though their ranks within the second pair are 0 and 1.

In Gluon, ``gl.num_ctas()`` returns the compile-time value 4 in both cases.
``hopper.cluster.num_ctas()`` returns the actual cluster size at runtime,
either 4 or 2.

When is fallback safe?
~~~~~~~~~~~~~~~~~~~~~~

**When CUDA splits a program, each pair must be able to finish on its own.**
The result must be correct regardless of how CUDA schedules the pairs.
By setting ``cluster_fallback=True``, you promise that both conditions hold
for your inputs and launch configuration. The compiler does not check them.

For example, the :doc:`multi-CTA tutorial </getting-started/tutorials/gluon/multicta>`
computes ``C = A @ B`` with 512 output rows. CTAs 0 and 1 compute the
first 256 rows, and CTAs 2 and 3 compute the rest. Each pair covers the
entire reduction dimension and can read all of ``B``. A reduction that
exchanges partial sums between pairs through shared memory needs the
full cluster.

When deciding whether to enable fallback, check how the pairs interact.

* **Reads and writes.** Each pair may load its own copy of a tile that the
  full cluster loads once by multicast. This is safe for read-only ``B`` in
  the example. If an output aliases an input, one pair can overwrite data
  before the other reads it.
* **Synchronization.** A cluster barrier waits only for the CTAs in the
  running cluster. The other pair may not have started. Each pair can
  perform its own ``atomic_load`` or ``atomic_poll`` of a replicated value.
  Make sure repeated reads are safe and each pair can make progress.
  Atomic updates still execute once per logical element. A pair cannot
  use the result of an update performed by another pair. The same ordering
  constraints apply to inline assembly and external calls.
* **Asynchronous operations.** Match barrier arrivals, transaction bytes,
  and waits to the CTAs that participate in each phase, including pipeline
  startup. In the tutorial, both MMA pairs must finish reading ``B`` before
  the full cluster can reuse its buffer. A fallback pair waits only for
  its own MMA. The kernel checks ``hopper.cluster.num_ctas()`` and sets
  the arrival count to 2 for the full cluster or 1 for a pair.
  When several CTAs share one barrier, the compiler scales the count
  passed to ``mbarrier.init`` by the number of CTAs sharing it in the
  running cluster. ``from_cta`` also uses physical ranks. For example,
  ``from_cta=0`` sends from logical CTA 0 in a full cluster, and from
  logical CTAs 0 and 2 within their respective fallback pairs.
* **Shared-memory addressing.** In a fallback pair, a CTA can access its
  own shared memory and its partner's. For example, logical CTA 2 can use
  ``hopper.async_store`` to write to CTA 3. The compiler maps their logical
  ranks to physical ranks 0 and 1. Keep all shared-memory communication
  within the pair, including transfers used by layout conversions,
  reductions, and broadcasts of atomic results.

Cluster launch control
~~~~~~~~~~~~~~~~~~~~~~

With cluster launch control (CLC), a fallback pair can cancel a pair that
owns a different slice of a tile. ``hopper.cluster.first_ctaid(0)`` and
``clc_result.first_ctaid(0)`` give the first CTA's X coordinate at launch
and after a successful cancellation, respectively. Dividing the stolen
coordinate by ``gl.num_ctas()`` gives ``clc_result.program_id(0)``.
The remainder identifies the slice. Layouts use the launch-time CTA ranks.

The :doc:`multi-CTA matmul example
</getting-started/examples/gluon/matmul-multicta>` uses the output layout
to adjust the stolen tile's row and column offsets. For example, if
CTAs 2 and 3 cover the last 256 rows and steal the first pair's slice,
the scheduler subtracts 256 from the row origin for A and C. Kernels
must also account for masks, values, and side effects specific to a slice.

Launch requirements
~~~~~~~~~~~~~~~~~~~

Fallback requires ``num_ctas > 2`` and a launcher built with CUDA 12.8 or
newer headers. Otherwise CUDA uses the fixed cluster size. Combining
``cluster_fallback=True`` with ``launch_cooperative_grid=True`` raises a
``ValueError``. ConSan and GSan (including ``gsan-profile``) report a
compile error when fallback is enabled.
