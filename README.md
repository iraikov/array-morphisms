# Array Morphisms

[![Chicken Scheme](https://img.shields.io/badge/Chicken-Scheme-orange.svg)](https://call-cc.org/)

A CHICKEN Scheme library for numerical arrays. Operations build expressions that are computed only when their result is needed. Reshapes, transposes and slices are views that copy nothing; they are described by the index functions of the Mathematics of Arrays (MoA). Computations that run many times reuse their buffers.

## Features

- **Lazy evaluation**: operations build expression trees, which are computed when you call `realize`.
- **Views without copies**: reshape, transpose and slice change how an array is read, not its data.
- **Buffer reuse**: a computation that runs many times plans its buffers once and reuses them.
- **BLAS**: matrix products and convolutions run on a pluggable BLAS backend.
- **Kernel backends**: pluggable whole-array kernels for activations, arithmetic, reductions and copies, which give the same results as the Scheme loops they replace.
- **Scans**: cumulative sums, products, maxima and minima along an axis, and scans with your own combining expression; each value equals that of a plain loop.
- **Devices**: device arrays keep values on a device between calls of a compiled function, with the host as a device of its own; `array-morphisms-gpu` adds OpenCL and CUDA devices.
- **Frame lifting**: apply a function to every cell of a frame (every example of a batch, or every attention head) as one computation; each cell gets exactly the values it would get on its own.
- **Element types**: f64, f32, s64 and s32.
- **Category-theoretic model**: array computations as morphisms, maps that preserve the structure of arrays.

## Installation

```bash
# Install array-morphisms
chicken-install array-morphisms
```

Or clone from GitHub:

```bash
git clone https://github.com/iraikov/array-morphisms.git
cd array-morphisms
chicken-install .
```

## Quick Start

```scheme
(import array-morphisms-core
        array-morphisms-basic-ops
        array-morphisms-structural-ops
        array-morphisms-realization)

;; Arrays with data
(define x (morph-from-list '(1.0 2.0 3.0 4.0 5.0 6.0) '(6) 'f64))
(define y (morph-from-list '(2.0 4.0 6.0 8.0 10.0 12.0) '(6) 'f64))

;; An expression: nothing is computed or allocated yet
(define z (morph+ (morph-map (lambda (a) (* a a)) x) y))

;; Compute it
(define result (realize z))   ; an array with data
(morph->list result)          ; => (3.0 8.0 15.0 24.0 35.0 48.0)

;; Views: none of these copies data
(define matrix (morph-reshape x #(2 3)))                ; 2 x 3
(define transposed (morph-transpose matrix))            ; 3 x 2
(define corner (morph-slice transposed '(0 0) '(2 2)))  ; top-left 2 x 2
```

## Core Concepts

### Morphisms vs Arrays

Every value is a **morphism**. It is one of two kinds:

- a **concrete array**, which holds data, with a shape, a dtype and strides;
- an **expression**, a computation not yet done, held as a tree of operations.

`realize` turns an expression into a concrete array.

```scheme
;; A concrete array: the data is stored
(define concrete (morph-from-list '(1.0 2.0 3.0) '(3) 'f64))

;; An expression: the sum is not computed yet
(define expr (morph+ concrete concrete))

;; realize computes it
(define result (realize expr))  ; a concrete array
```

### Index Functions

Each expression has an **index function**, which says how an element of
the result is found from its operands:

- **affine** index functions rearrange elements (reshape, transpose, slice);
- **compute** index functions compute elements (arithmetic);
- **window** index functions read windows of elements (convolution, pooling);
- **reduction** index functions combine elements (sum, mean, max).

```scheme
;; Affine: stride-2 slice
(define downsampled (morph-slice x '(0) '(16) 2))

;; Compute: element-wise multiplication
(define scaled (morph* x (morph-from-list '(2.0) '(1) 'f64)))

;; Reduction: sum all elements
(define total (morph-reduce 'sum x))
```

### Zero-Copy Structural Operations

Structural operations make views, which read the same data in another
order:

```scheme
(define x (morph-from-list '(0.0 1.0 2.0 3.0 4.0 5.0 6.0 7.0) '(8) 'f64))

;; Non-contiguous slice (stride 2)
(define strided (morph-slice x '(0) '(8) 2))  ; (0.0 2.0 4.0 6.0)

;; Reshape works on views that skip elements, too
(define as-2x2 (morph-reshape strided #(2 2)))  ; ((0.0 2.0) (4.0 6.0))

;; Transpose
(define transposed (morph-transpose as-2x2 '(1 0)))  ; ((0.0 4.0) (2.0 6.0))
```

## Basic Operations

### Array Creation

```scheme
(morph-from-list '(1.0 2.0 3.0) '(3) 'f64)  ; from a list
(make-morphism data-vector #(3) 'f64)       ; from an SRFI-4 vector (f64vector, ...)
```

### Arithmetic

```scheme
(morph+ a b)    (morph- a b)    (morph* a b)    (morph/ a b)
(morph-pow a b)

;; Unary operations
(morph-negate a)  (morph-abs a)  (morph-sqrt a)
(morph-exp a)     (morph-log a)  (morph-sin a)   (morph-cos a)
```

### Comparison

```scheme
(morph> a b)  (morph< a b)  (morph= a b)  (morph>= a b)  (morph<= a b)
;; The result is f64: 1.0 where true, 0.0 where false
```

### Structural Operations

```scheme
;; Reshape (-1 stands for the size that makes the total match)
(morph-reshape m #(2 3))      ; to 2 x 3
(morph-reshape m '(2 -1))     ; to 2 x whatever fits

;; Transpose
(morph-transpose m)           ; reverse all axes
(morph-transpose m '(1 0))    ; 2-D transpose
(morph-transpose m '(0 2 1))  ; swap the last two axes

;; Slice
(morph-slice m '(0) '(10))      ; elements 0 to 9
(morph-slice m '(0) '(10) 2)    ; every other element

;; Stack and concatenate
(morph-stack (list m1 m2 m3) 0)   ; along a new axis 0
(morph-concat (list m1 m2) 0)     ; along the existing axis 0
```

### Functional Operations

```scheme
;; Map applies a function to each element
(morph-map (lambda (x) (* x x)) arr)

;; Reduce combines elements over the given axes
(morph-reduce 'sum arr)           ; sum of all elements
(morph-reduce 'mean arr '(0))     ; mean over axis 0
(morph-reduce 'max arr '(1 2))    ; maximum over axes 1 and 2

;; With a frame rank (the fifth argument), the leading axes form a frame,
;; and each cell is reduced exactly as it would be on its own (see Frame
;; Lifting)
(morph-reduce 'sum arr '(2) #f 1) ; [F M N] -> [F M]: the row sums of each [M N] cell

;; Scan along an axis (see Scans)
(morph-cumsum arr 0)                         ; running sums down axis 0
(morph-scan 'max arr 1 reverse?: #t)         ; running maxima from the right
(morph-scan '(lambda (a b) (+ (* a 0.9) b)) arr 1)   ; your own combining step

;; Fold and scan over the batch axis
(batch-fold fn init batched-m)
(batch-scan fn init batched-m)
```

## Memory Reuse with Execution Context

A computation that runs many times can reuse its buffers through an
execution context. The first run records the buffers it allocates; the
context then plans one set of buffers, and later runs use them:

```scheme
(import array-morphisms-context)

(define ctx (make-morphism-context))

;; First run: record the allocations, then plan the buffers
(realize/ctx ctx morphism)
(finalize-context! ctx)

;; Later runs: reset, then compute into the planned buffers
(reset-context! ctx)
(realize/ctx ctx morphism)
```

A later run overwrites the buffers of the run before it, so copy a result
you want to keep.

## Type System

Arrays hold one of four element types (dtypes):

| dtype   | Elements                      |
|---------|-------------------------------|
| `'f64`  | double-precision floats       |
| `'f32`  | single-precision floats       |
| `'s64`  | 64-bit signed integers        |
| `'s32`  | 32-bit signed integers        |

How results get their dtype:
- an operation on two dtypes gives the one that comes first in the order
  f64, f32, s64, s32 (so s64 with f32 gives f32);
- transcendental functions and activations (exp, log, sin, relu, ...) of
  integers give f64;
- reductions keep the dtype, except that a mean of integers gives f64.

`(morph-cast m dtype)` converts each element to another dtype: to `'f32`
it rounds to single precision, and to an integer dtype it truncates.

In a compiled SSA training graph, each parameter's gradient has the
parameter's dtype. When an `'f32` parameter meets `'f64` values, the
backward pass computes in `'f64`, as the rules above require, and casts
the gradient to `'f32` at the end.

`ssa-vjp` returns one gradient per parameter, in the order of the
parameters. A parameter that no gradient reaches gets zeros of its shape
and dtype. This includes a parameter reached only through a max reduction,
whose derivative is not computed. A `morph-map` runs like any element-wise
op, but its procedure has no derivative: `ssa-vjp` raises an error when
the input of a map depends on a trainable parameter.

Slices, constant pads, stacks and concatenations can be part of a compiled
SSA graph, and their gradients go back to their inputs: a slice passes back
the incoming gradient padded with zeros, a pad passes back the part of it
that holds the input, and a stack or concatenation gives each input its
part. A slice with a step above 1, and edge or reflect padding, have no
derivative: `ssa-vjp` raises an error when their input depends on a
trainable parameter, as for `morph-map`.

Comparisons (`morph>`, `morph<`, `morph>=`, `morph<=`, `morph=`) can also be
part of a compiled SSA graph. Their results are 0.0 and 1.0, and they pass
no gradient to their inputs.

## Performance Tips

1. **Realize once.** Build the whole expression, then call `realize` on
   the result, not on each step.
2. **Use views.** Reshape, transpose and slice cost almost nothing.
3. **Use a context** for a computation that runs many times.
4. **Batch.** Process many arrays as one (see Frame Lifting).

```scheme
;; Good: one expression, realized once
(define result (realize (morph-sqrt (morph+ (morph* a b) c))))

;; Good: a context for repeated inference
(define ctx (make-morphism-context))
(realize/ctx ctx model-output)  ; first run: records the buffers
(finalize-context! ctx)
;; ... later ...
(reset-context! ctx)
(realize/ctx ctx model-output)  ; reuses the buffers

;; Slower: realizing every step stores every intermediate array
(define temp1 (realize (morph* a b)))
(define temp2 (realize (morph+ temp1 c)))
(define result (realize (morph-sqrt temp2)))
```

## BLAS Backends

Matrix products (matmul, matvec, dot, axpy) and convolutions run on a
pluggable BLAS backend (`array-morphisms-blas-exec`). There are four tiers:

| Tier | Package | Dependencies | Default? |
|---|---|---|---|
| Pure Scheme | built in | none | fallback only |
| microBLAS | built in (`array-morphisms-micro-blas-backend`) | none (vendored, header-only) | yes, auto-registered |
| System BLAS | separate egg: [`array-morphisms-blas`](https://github.com/iraikov/array-morphisms-blas) | the `blas` egg + a system BLAS library | opt-in |
| crunch | separate egg: `array-morphisms-crunch` (`make-crunch-blas-backend`) | the `crunch` egg (CHICKEN 6) | opt-in |

The microBLAS backend needs no other library. It is registered when the
library loads, unless another backend was registered first, so
`array-morphisms` never needs a system BLAS library. For more speed,
install the `array-morphisms-blas` egg and register its backend, which
replaces the default:

```scheme
(import array-morphisms-blas-egg-backend)
(register-blas-backend! (make-blas-egg-backend))
```

The crunch tier compiles its matrix and convolution kernels from Scheme to
C with CHICKEN 6's crunch compiler, and splits large products across
threads. It needs no C library beyond libm and pthreads.

### Batched matrix multiply

`morph-matmul` multiplies batches as well as matrices. When an operand has
rank 3 or more, its leading axes are a *frame* and its last two axes are
the matrices (the *cells*):

```scheme
(morph-matmul A B)   ; A [F.. M K], B [F.. K N] -> [F.. M N]
(morph-matmul A W)   ; A [F.. M K], W [K N]     -> [F.. M N]  (W shared by every cell)
(morph-matmul W B)   ; W [M K],     B [F.. K N] -> [F.. M N]
```

Two matrices give the plain `matmul` node. Batches give one `batch-matmul`
node, which `morph-batch-matmul` also builds. Both operands must have the
same frame, unless one of them is a plain matrix shared by every cell.

Each cell of the result has exactly the values that the 2-D product of
that cell would have, because it runs the same GEMM kernel. When the rows
of a cell lie further apart than its width, as when frame axes come
between the cell's axes, the cell counts as the same matrix stored
contiguously.

To read a cell in place, the backend needs GEMM kernels that take an
offset into a vector. `make-blas-backend` takes these, and DOT kernels
with offsets, as four optional arguments after its 20 required ones:

```scheme
(make-blas-backend name gemm-f64 gemm-f32 ...   ; the 20 required kernels
                   gemm-offset-f64 gemm-offset-f32 dot-offset-f64 dot-offset-f32)
;;   gemm-offset: (M N K alpha A off-A lda transa B off-B ldb transb beta C off-C)
;;   dot-offset:  (N x off-x y off-y) -> number
```

microBLAS, the system-BLAS egg and the crunch egg supply them. A backend
without them still works: each cell is copied into a scratch buffer
first, which gives the same values more slowly.

### Prepared GEMM

`execute-blas-gemm/into!` and `execute-blas-gemm-strided/into!` check
their operands (dtype, rank, layout, size) on every call. Code that
multiplies arrays of the same shapes, strides and dtype many times can
check them once:

```scheme
(define plan (prepare-blas-gemm/into A B))   ; or prepare-blas-gemm-strided/into
(execute-gemm-plan/into! plan A B result-data)
```

A plan records the backend kernel to call and its arguments. It is used
only while BLAS is enabled and the backend it was made for is still the
registered one; otherwise `execute-gemm-plan/into!` calls the matching
`execute-blas-*` procedure. `gemm-plan-uses-kernel?` tells whether a plan
calls a backend kernel. SSA replay plans prepare their matrix products
this way when they are compiled.

## Element-wise Kernel Backends

Element-wise operations, reductions and strided copies can run on a
pluggable *activation backend* (`array-morphisms-activation-exec`), which
is registered apart from the BLAS backend. It holds whole-array kernels,
one per op and dtype (f32 or f64), for:

- the activations `relu`, `sigmoid` and `tanh`, and the derivative ops
  `relu-deriv`, `sigmoid-deriv` and `tanh-deriv` that the backward pass emits;
- the binary ops `add`, `sub`, `mul` and `div`;
- reductions of row-major 2-D arrays over axis 0 or 1;
- scans (sum, prod, max, min) of row-major arrays along any axis;
- copies of strided views into row-major order.

When an SSA replay plan is compiled, each element-wise binding is lowered
to a segop (see below). A binding that applies one of these ops directly to
row-major operands of the output's shape gets the `segop/activation-unary`
or `segop/activation-binary` executor, which uses the backend's kernel for
its op and dtype at execution time.

Reductions and strided copies use their kernels wherever arrays are
realized, not only during replay. When no backend is registered, when it
has no kernel for that op and dtype, or when the operand and output
dtypes differ, the Scheme loops run instead.

The kernels compute exactly what the Scheme loops compute, so registering
a backend changes speed, not results.

### Fusion

`ssa-vjp` runs a fusion pass on the program it builds. A forward program
from `morphism-to-ssa` is fused by `ssa-realize/ctx` at its first trace, in
place, under the policy and the backends in effect then;
`ssa-program-fused?` tells whether a program has been through the pass.
Differentiate a forward program before realizing it through a context:
`ssa-vjp` refuses a program with fused bindings. The pass can fuse an
element-wise binding into the element-wise binding that consumes it,
anywhere later in the program, when that consumer is the binding's only use
and reads it once. Either binding may read inputs that broadcast to its
shape; a broadcast read of the binding itself is not fused. A program
output counts as a use, so a binding whose value is an output is never
fused away. A fused binding (op `fused`) computes both bindings in one
segop and never stores the intermediate value. Chains are fused to the end
in one pass, and an input that both bindings read is read once.

The pass also fuses element-wise bindings with reductions, in two ways:

- An element-wise binding read by a reduction is computed inside the
  reduction, so its values are summed without being stored first. If other
  bindings also read it, the fused reduction stores it for them as a second
  output. This covers bias gradients, whose values the weight gradient also
  reads.
- An element-wise binding that reads only a reduction's result becomes the
  reduction's final step (its *finalize*). For example, rmsnorm's
  `(mean(x*x) + eps)^-0.5` becomes one segop.

A fused reduction adds its values in the same order as the unfused one, so
results do not change. Sums of rank-1 arrays are not fused, because their
order is left to the BLAS backend.

A matrix product is treated as a reduction too. Element-wise bindings that
read only its result become its *epilogue*, which is applied to the stored
product in place, so the product needs no buffer of its own. The default
policy fuses one op on the product, or on the product and a bias row; `'all`
also fuses chains of ops and other inputs.

A fused binding can also have several outputs. An element-wise binding
with other readers can still be fused into one of them, and it keeps its
value as a second output for the others. Two element-wise bindings of the
same shape that read a common input, where neither depends on the other,
can be computed in one pass, which reads that input once.

Whether a legal fusion is made depends on the policy, the value of the
parameter `segop-fusion` (`array-morphisms-ssa`):

- `#t` (the default) fuses only what some segop backend can run natively,
  as one compiled kernel. On the host, a fused segop runs its body as
  compiled Scheme closures, which are slower than the separate bindings'
  loops and kernels. So the default fuses a pair only when the active
  activation backend holds a *fused kernel* for the body the fusion would
  make (see below), or when a code generator, such as the one of
  `array-morphisms-crunch`, will compile it. With no such backend, it
  fuses nothing.
- `'all` fuses every legal pair.
- `#f` runs no fusion pass.

Segop backends say what they can run natively. Each one has a kind: `host`
(Scheme executors only), `catalogue` (a fixed set of compiled kernels) or
`codegen` (backends that generate a kernel for each body, such as
`array-morphisms-crunch-codegen`). Each may also
answer a native-capability query, `native?`, on a layout-free segop
template (`make-segop-template`). The fusion pass asks this query, through
`segop-native?`, before it fuses, and predicts each input's layout: the
values of bindings that allocate, and reshapes of such values, are
expected to be flat; other views are not. The registry backend is a catalogue
backend. It answers from the fused kernels of the active activation
backend, which are keyed by the body's canonical form
(`canonical-scalar-body`): commutative operands in a fixed order, inputs
numbered by first occurrence. It runs a matching segop as
`segop/fused-kernel` when every input is flat and of the output's dtype.

A template made for a fusion also names its *fusion class*, the kind of
fusion that would make it: `map` (a map into a map), `kept` (a map into
one of its readers, kept as an output for the others), `horizontal` (two
maps over a common input), `redomap` (a map into a reduction), `epilogue`
(a map after a reduction) or `gemm-epilogue` (a map after a matrix
product). A backend can answer differently for each class, so that the
default policy makes only the kinds of fusion that it runs faster.

An activation backend holds fused kernels through
`activation-backend-add-fused-kernel!`. The crunch backends of
`array-morphisms-crunch` hold kernels for the bodies the pass forms most
often in backward passes, such as `g * relu-deriv(x)`, and for Llama's
`b * silu(a)`. An activation backend can also hold *column-sum kernels*
(`activation-backend-add-colsum-kernel!`), which compute a body and sum it
over the rows in one pass; the crunch backends currently hold none.
`replay-plan-stats` reports under `fused` how many fused bindings run as a
native kernel and how many on the host.
`ssa-fusion-pass-stats` lists the fused bodies the pass formed
(`candidates`, and `red-candidates` for reductions), counts the fusions
with several outputs (`kept`, `horizontal`, `dead-outputs`), counts the
fusions made in each class (`classes`), and counts the pairs it left
unfused, by reason (`missed`). Run under `'all`, it shows which fused
kernels would be worth adding.

Fusion does not change results. A fused binding rounds each intermediate
value to its dtype, as storing it in an array would (`(cast f32 ...)` in its
body), so an `'f32` chain computes exactly what the separate bindings
compute, and a program gives the same values under `'all` and `#f`.
Set the policy globally, as in `(segop-fusion 'all)`, or around `ssa-vjp`
with `(parameterize ((segop-fusion #f)) ...)`.
`segop-fusion-max-rounds` bounds the number of rounds of the pass (16 by
default), and `ssa-fusion-pass-stats` reports the last run.

No activation backend is registered by default. The `array-morphisms-crunch`
egg provides two backends; the threaded one splits large arrays across
threads:

```scheme
(import array-morphisms-activation-exec
        array-morphisms-crunch-activations)
(register-activation-backend! (make-crunch-threaded-activation-backend))
```

The activation op names are registered by default. The binary op names are
registered by the backend constructors, so until then `add`, `sub`, `mul`
and `div` use the ordinary `segop/flat-binary` executor. Other names can be
registered with `register-activation-op!` and `register-binary-op!`.
Registering a name only selects the executor, and only for ops that have an
entry in the scalar-op table. For a new activation to appear in
differentiable SSA graphs it also needs a table entry, a `morph-<op>`
constructor, a VJP rule in `ssa-vjp` and a case in `rebuild-morphism`.

## Stop-gradient

`morph-stop-gradient` (`array-morphisms-structural-ops`) and
`var-stop-gradient` (`array-morphisms-grad`) return their input unchanged,
but no gradient passes through them:

```scheme
(define z-next (var-stop-gradient (var-tanh (var+ (var-matmul z w) x))))
```

In an SSA program a stop-gradient is a view, so it copies nothing.
`ssa-vjp` emits no backward bindings for a part of the program that a
loss reaches only through a stop-gradient. That part costs a forward pass
only, and its buffers are freed after their last forward use. A recursion
can therefore run some steps without gradients and the last one with
gradients, all in one program.

## SSA Functions

An SSA function (`array-morphisms-function`) is a computation compiled
once and evaluated many times. It has named arguments and named
outputs, and it can also return the gradients of its outputs with
respect to some of its arguments:

```scheme
(import array-morphisms-function)

(define f
  (make-ssa-function
   (lambda (args)                         ; alist: name -> variable
     (let ((h (var-tanh (var-matmul (cdr (assq 'x args)) (cdr (assq 'w args))))))
       `((loss . ,(var-mean (var* h h)))
         (h . ,(var-stop-gradient h)))))
   wrt: '(w) scalar-output: 'loss))

(let-values (((outputs grads) (ssa-function-call f `((x . ,x) (w . ,w)))))
  ;; outputs: ((loss . array) (h . array)); grads: ((w . array))
  ...)
```

- **Specializations.** The first call with given argument shapes and
  dtypes builds the expression, compiles it and traces its buffer use.
  Later calls with the same shapes replay the compiled plan. Other shapes
  compile another specialization. `max-specializations:` bounds how many
  are kept; the least recently used one is dropped first.
- **Arguments.** Every call binds every argument to an array. Parameters
  are arguments like any other, so the same function runs with other
  weights, such as an averaged copy, without compiling again. An argument
  is used in place when it is row-major and not a buffer of a context;
  otherwise it is copied first. This includes an output of an earlier call
  passed back as an argument.
- **Gradients.** `wrt:` names the arguments to differentiate, or is a
  predicate on names. The gradients are those of the scalar output named
  by `scalar-output:` (seeded with 1), plus, for each output named in
  `cotangents:` (or every output, with `cotangents: 'all`), the
  vector-Jacobian product with the array the call gives for it in its own
  `cotangents:`.
  There is no `loss:` keyword: `make-ssa-function` refuses it, and its
  message says to name the output with `scalar-output:`.
- **Outputs** live in the specialization's buffers until its next call.
  `copy?: #t` returns copies, and `into:` writes chosen outputs into given
  vectors.
- **Contexts.** Each specialization owns its context. With `context: ctx`
  the function runs in `ctx` instead and has one specialization.
- **Tracing on the arguments.** With `trace-with-arguments?: #t`, the
  expression is built on the first call's argument arrays. The build
  procedure may then reach an argument through its own closure, as a layer
  that holds its weights does.
- **Dry traces.** A first call that runs on another device traces on the
  host only to record its buffer plan. That trace is dry: it records the
  same allocations and builds the same replay plan as a computing trace,
  but runs no kernel and commits no memory for its buffers. The
  parameter `dry-trace` sets when: `#t` (the default) for calls on
  another device, `#f` never (`AM_DRY_TRACE=0` sets this default), and
  `'always` for every first call, a host call then replaying the plan to
  get its results.
- **Preparing.** `(ssa-function-prepare! f bindings)` compiles and traces
  the specialization for `bindings` without running the call, so that
  the next call replays. Use it to compile the specializations a run
  needs before timing it.

`ssa-function-stats` reports, for each specialization, its compile and
trace times, whether its trace was dry, its call count, its replay plan,
the arguments it differentiates and the arguments its program does not
read. `ssa-function-plan-summary` describes a specialization's replay
plan and buffer pool, so that two plans can be compared with `equal?`.
nanograd's `make-am-function` wraps SSA functions for tensors and
variable trees.
Arguments may also be device arrays, which keep values on a device
between calls; see Device arrays and backends.

## Device arrays and backends

A device array keeps a value on a device between calls, so a program
that calls the same function many times on a GPU does not copy its
weights and state back and forth on every call. The device interface
(`array-morphisms-device-array`) is the same for every device. The host
is a device too, `(host-device)`, so code written against device arrays
runs, and can be tested, without a GPU. Other devices come from device
backends, such as the OpenCL and CUDA devices of `array-morphisms-gpu`.

All the examples below run in `csi` on the host device.

### Device arrays and the host device

A device array is an opaque value for one array on one device. It knows
its shape, its dtype, its device and its history, and its contents are
read only through `device-get` or `device-get-async`:

```scheme
(import array-morphisms-core array-morphisms-device-array)

(define dev (host-device))
(define a (morph-from-list '(1.0 2.0 3.0 4.0 5.0 6.0) '(2 3) 'f64))

(define x (device-put a dev label: "batch"))   ; a copy of a on dev
(device-array-shape x)                 ; => (2 3)
(device-array-dtype x)                 ; => f64
(device-array-describe x)
;; => "f64 (2 3) on host, put on the device with label \"batch\"."
(morph->list (device-get x))           ; => ((1.0 2.0 3.0) (4.0 5.0 6.0))

(define z (device-zeros dev '(2 2) 'f32))
(morph->list (device-get z))           ; => ((0.0 0.0) (0.0 0.0))

(define c (device-copy x label: "ema"))
(device-array-free! x)
(morph->list (device-get c))           ; => ((1.0 2.0 3.0) (4.0 5.0 6.0))
(device-array-describe c)
;; => "f64 (2 3) on host, copied with label \"ema\" from an f64 (2 3)
;;     array (put on the device with label \"batch\")."
(device-array-describe x)
;; => "f64 (2 3) on host, put on the device with label \"batch\", freed."
```

- `device-put` copies a host array to a device. `label:` names the
  array in its history and in messages.
- `device-get` waits for the call that writes the array and returns its
  contents as a fresh host array. With `into:`, a typed vector of the
  array's dtype, it writes the contents into that vector instead.
- `device-zeros` makes an array of zeros on a device, and `device-copy`
  a new array with the same contents on the same device.
- `device-array-free!` releases an array's memory now. A device array
  that is collected releases its memory too, so `device-array-free!` is
  for memory that is needed again before the next collection.
- A device array's history says where it came from (put, zeros, copy,
  output or gradient of a call, output of a loop) and what became of it
  (live, freed, consumed by a call, or written by a call that failed).
  `device-array-describe` gives it as one sentence, and
  `device-array-live?`, `device-array-consumed?` and
  `device-array-failed?` test the state.

On the host device a device array holds a private copy of its array, and
every call finishes before it returns, so every value is ready at once.

### What a call returns

An SSA function (see SSA Functions) takes device arrays as arguments as
well as host arrays. A call runs on the device of its device arrays, and
all the device arrays of one call must be on one device. With no device
arrays, the call runs on the device of the registered backend that takes
device arrays, uploading its host-array arguments, or else on the host.

The call options choose what form each output comes back in:

| Option | The output comes back as |
|---|---|
| (none) | a host array, overwritten by the next call unless `copy?: #t` |
| `keep: '(name ...)` | a device array on the call's device |
| `keep-gradients: #t` | every gradient as a device array |
| `fetch: '(name ...)` | an array future: a host copy that the caller takes with `future-value` when it needs it |
| `observe: '(name ...)` | computes outputs declared with `observe:` in `make-ssa-function`; other calls do not compute them at all |

```scheme
(import array-morphisms-core array-morphisms-grad
        array-morphisms-function array-morphisms-device-array)

(define (arg name args) (cdr (assq name args)))

(define f
  (make-ssa-function
   (lambda (args)
     (let ((y (var-matmul (arg 'x args) (arg 'w args))))
       `((loss . ,(var-mean (var* y y)))
         (y . ,y)
         (y-sum . ,(var-sum y)))))
   wrt: '(w) scalar-output: 'loss observe: '(y-sum) name: 'f))

(define dev (host-device))
(define x (device-put (morph-from-list '(1.0 2.0 3.0 4.0) '(2 2) 'f64) dev label: "batch"))
(define w (device-put (morph-from-list '(0.5 0.0 0.0 0.5) '(2 2) 'f64) dev label: "weights"))

(define-values (outs grads)
  (ssa-function-call f `((x . ,x) (w . ,w))
                     keep: '(y) keep-gradients: #t fetch: '(loss)))

(device-array-describe (cdr (assq 'y outs)))
;; => "f64 (2 2) on host, output y of f call 1."
(morph->list (future-value (cdr (assq 'loss outs))))   ; => 1.875
(device-array-describe (cdr (assq 'w grads)))
;; => "f64 (2 2) on host, the gradient for argument w of f call 1."
(map car outs)                                          ; => (loss y)

(define-values (outs2 grads2)
  (ssa-function-call f `((x . ,x) (w . ,w)) observe: '(y-sum)))
(morph->list (cdr (assq 'y-sum outs2)))                 ; => 5.0
```

- A call with `observe:` uses a specialization of its own; the
  specialization that the other calls use is not changed. An observed
  output cannot be the scalar output, have a cotangent or be donated.
- `ssa-function-call` waits for its work. A device array or future it
  returns is ready, except for later work that writes it.

### Donation and consumed arrays

`donate:` in `make-ssa-function` lists pairs `(output . argument)`. The
output may be written into the memory of the device array bound to the
argument, and the call then consumes that device array. This is how a
state, such as a recurrent state or the parameters of a model, is
updated on a device without a second buffer:

```scheme
(import (chicken condition)
        array-morphisms-core array-morphisms-grad
        array-morphisms-function array-morphisms-device-array)

;; One step of s <- 0.5 s + u.  The output s is written into the memory
;; of the argument s.
(define step
  (make-ssa-function
   (lambda (args)
     `((s . ,(var+ (var* (cdr (assq 's args))
                         (make-var (morph-from-list '(0.5 0.5) '(2) 'f64) #f))
                   (cdr (assq 'u args))))))
   donate: '((s . s)) name: 'step))

(define dev (host-device))
(define u (device-put (morph-from-list '(1.0 2.0) '(2) 'f64) dev label: "u"))
(define s0 (device-put (morph-from-list '(0.0 0.0) '(2) 'f64) dev label: "s0"))

(define-values (outs grads) (ssa-function-call step `((s . ,s0) (u . ,u))))
(define s1 (cdr (assq 's outs)))           ; a donated output is always a device array
(morph->list (device-get s1))              ; => (1.0 2.0)
(device-array-consumed? s0)                ; => #t
(device-array-describe s0)
;; => "f64 (2) on host, put on the device with label \"s0\", consumed by
;;     step call 1 (donated to argument s)."

(handle-exceptions e
    (list (device-array-error-kind e)              ; => consumed
          (get-condition-property e 'exn 'message))
  (device-get s0))
;; message: "device-get: the device array f64 (2) on host, put on the
;; device with label \"s0\", consumed by step call 1 (donated to argument
;; s). Its value can be kept by asking for it with fetch: in the call that
;; donates it, or with device-get-async before that call."

(define-values (outs2 grads2) (ssa-function-call step `((s . ,s1) (u . ,u))))
(morph->list (device-get (cdr (assq 's outs2))))   ; => (1.5 3.0)
```

- `make-ssa-function` checks the form of `donate:`: no output may be
  donated twice, and no argument may receive two outputs.
- A specialization checks, when it compiles, that each donated output
  has the shape and dtype of its argument. The message names both, for
  example `output s (f64 ()) is donated to argument s (f64 (2))`.
- A host array bound to a donated argument is not consumed, and the
  output still comes back as a device array.
- On the host device, a donated output is not copied. It keeps the
  memory the call computed it in, and the memory of the consumed device
  array takes that place for the next call. An output is copied when
  this cannot work: for example when it is an argument returned as it
  is, or when another output has the same values. The first such copy
  gives a warning, through `ssa-function-warning-handler`. An output
  computed in memory more than twice its size is also copied, without a
  warning, so that it does not hold that memory. The `donation` entry
  of `ssa-function-stats` counts the outputs moved and the outputs
  copied, with the reason for each copy.
- Using a consumed device array again is an error that names the call
  that consumed it. To keep its value, fetch the output in the call that
  donates it, or take `device-get-async` of the array before that call.
- When a call fails after its work was queued, the device arrays donated
  to it may be partly overwritten. They are marked as written by a failed
  call, and using one again is reported with that call's error.

### Updates inside the call

`update:` in `make-ssa-function` adds outputs computed from the
gradients in the same program, such as an optimizer's step. Each
specialization appends these expressions to its forward and backward
program, so one call computes the gradients and uses them, and the
gradients never leave the program: the call returns no gradients.
`update-arguments:` names the arguments only the update reads, such as a
learning rate or an optimizer's state; the build procedure does not
receive them.

```scheme
;; Least squares in w, with an SGD step on w inside each call.
(define f
  (make-ssa-function
   (lambda (args)
     (let ((d (var- (var-matmul (cdr (assq 'x args)) (cdr (assq 'w args)))
                    (cdr (assq 't args)))))
       `((loss . ,(var-mean (var* d d))))))
   wrt: '(w) scalar-output: 'loss
   update: (lambda (args grads)       ; variables of the arguments and of the gradients
             (let ((w  (var-value (cdr (assq 'w args))))
                   (g  (var-value (cdr (assq 'w grads))))
                   (lr (var-value (cdr (assq 'lr args)))))
               `((w-new . ,(morph- w (morph* lr g))))))
   update-arguments: '(lr)
   donate: '((w-new . w))))

;; Each call returns the loss and w-new, written over the device array of w.
(define-values (outs grads)
  (ssa-function-call f `((x . ,x) (w . ,w) (t . ,t) (lr . ,lr))))
```

- The update's outputs must not have the names of the build's outputs.
- A function traced on its arguments may bind the update's arguments to
  device arrays on another device, since only the update reads them.
- `ssa-function-loop` with `until:` refuses a function with an update;
  a loop with `steps:` runs it.
- nanograd's training state (`device-train-place` of nanograd-device-train)
  folds clipping, the optimizer and a moving average into a compiled
  function this way.

### Calls that do not wait

`ssa-function-call/async` queues a call and returns at once, with three
values: the outputs, each a device array or, when named in `fetch:`, an
array future; the gradients, as device arrays; and a completion, which
stands for the call itself:

```scheme
(import array-morphisms-core array-morphisms-grad
        array-morphisms-function array-morphisms-device-array)

(define (arg name args) (cdr (assq name args)))

(define f
  (make-ssa-function
   (lambda (args)
     (let ((y (var-matmul (arg 'x args) (arg 'w args))))
       `((loss . ,(var-mean (var* y y))) (y . ,y))))
   wrt: '(w) scalar-output: 'loss name: 'f))

(define dev (host-device))
(define x (device-put (morph-from-list '(1.0 2.0 3.0 4.0) '(2 2) 'f64) dev))
(define w (device-put (morph-from-list '(0.5 0.0 0.0 0.5) '(2 2) 'f64) dev))

(define-values (outs grads done)
  (ssa-function-call/async f `((x . ,x) (w . ,w)) fetch: '(loss)))

(define loss (cdr (assq 'loss outs)))      ; an array future
(define y (cdr (assq 'y outs)))            ; a device array
(define gw (cdr (assq 'w grads)))          ; a device array

(ready? done)                              ; => #t at once on the host
(completion-description done)              ; => "f call 1 on host"
(morph->list (future-value loss))          ; waits for the call; => 1.875
(block-until-ready! done)                  ; waits, and signals the call's error, if any

(define later (device-get-async gw))       ; a copy of gw as it is now
(morph->list (future-value later))         ; => ((2.5 3.5) (3.5 5.0))
(morph->list (device-get y))               ; => ((0.5 1.0) (1.5 2.0))
```

- `ready?` tells, without waiting, whether a device array, an array
  future or a completion still waits for any work.
- `block-until-ready!` waits for any of the three and returns it.
  Waiting signals any error that the work found, so an error found on a
  device is reported when someone waits.
- `future-value` waits for an array future and returns its host array.
  Later calls return the same array.
- `device-get-async` returns an array future of a device array's
  contents as they are now: a later call that overwrites the array does
  not change the future's value.
- A device array that a call returns carries that call's completion, so
  `device-get` and `device-copy` wait for, or queue after, the call that
  writes it.

### Loops

`ssa-function-loop` calls a function again and again. After each
iteration, every donated output becomes the argument it is donated to;
the other arguments stay bound. It returns two values: the outputs of
the last iteration and a completion.

```scheme
(import (chicken condition)
        array-morphisms-core array-morphisms-basic-ops array-morphisms-grad
        array-morphisms-function array-morphisms-device-array)

(define (arr xs) (morph-from-list xs (list (length xs)) 'f64))

;; Halves x until it is at most tol.  The state is x and done; both are
;; donated, so each iteration's outputs become the next one's arguments.
(define halve
  (make-ssa-function
   (lambda (args)
     (let* ((get (lambda (n) (cdr (assq n args))))
            (x1 (var* (get 'x) (make-var (arr '(0.5)) #f))))
       `((x . ,x1)
         (done . ,(make-var (morph>= (var-value (get 'tol)) (var-value x1)) #f)))))
   donate: '((x . x) (done . done)) name: 'halve))

(define start `((x . ,(arr '(100.0))) (done . ,(arr '(0.0))) (tol . ,(arr '(1.0)))))

(define (iterations outs)
  (morph->list (device-get (cdr (assq 'loop-iterations outs)))))

;; Until done is not zero, at most 50 iterations.
(define-values (outs done-c) (ssa-function-loop halve start until: 'done max-steps: 50))
(block-until-ready! done-c)
(iterations outs)                                 ; => (7)
(morph->list (device-get (cdr (assq 'x outs))))   ; => (0.78125)

;; A fixed number of iterations.
(define-values (outs3 c3) (ssa-function-loop halve start steps: 3))
(morph->list (device-get (cdr (assq 'x outs3))))  ; => (12.5)

;; Reaching max-steps is an error, unless on-limit: 'stop.
(handle-exceptions e
    (device-array-error-kind e)                   ; => loop-limit
  (ssa-function-loop halve start until: 'done max-steps: 2))
(define-values (outs2 c2)
  (ssa-function-loop halve start until: 'done max-steps: 2 on-limit: 'stop))
(morph->list (device-get (cdr (assq 'x outs2))))  ; => (25.0)
(device-array-describe (cdr (assq 'x outs2)))
;; => "f64 (1) on host, output x of a loop of halve after 2 iterations."
```

- **The state** of a loop is its donated outputs, so a function without
  `donate:` cannot loop.
- **`until:`** names a donated output, such as `done` donated to
  `done`. The loop stops after the first iteration whose `until` output
  has a first element that is not zero. It runs a variant of the
  function in which every donated output keeps its argument's value once
  that argument is not zero, so an iteration after the stop changes
  nothing.
- **`steps:`** runs exactly that many iterations, without `until:`.
- **`max-steps:`** bounds a loop with `until:`. Reaching it signals a
  device-array error of kind `loop-limit`, whose message says how to
  stop instead: `on-limit: 'stop` ends the loop there without an error.
- **The outputs** are those of the last iteration. Donated outputs and
  those in `keep:` are device arrays, those in `fetch:` array futures,
  and the others host arrays. They also hold `loop-iterations`, a device
  array of one s64 element: the number of iterations run. The first
  iteration always counts; each later one counts when it starts with the
  `until` argument zero.
- **On a device whose backend runs loops,** the iterations after the
  first run on the device, without the host deciding after each one. The
  loop's errors, `loop-limit` included, are then signalled when its
  completion is waited on. Such a loop may run iterations after the stop,
  but the variant it runs keeps every output as the last counted
  iteration left it, so the outputs equal those of the loop on the host.
  `estimate:` names a one-element output that estimates the iterations
  still to run; the backend uses it to choose how many to queue at a
  time. `ssa-function-loop-function` gives the function that a loop
  runs, whose specializations hold its plans.

### Location errors

A call checks every binding before it runs or queues anything, and
reports all the problems it finds in one condition. The condition has
the kinds `exn` and `device-array`. `device-array-error-kind` gives the
kind of the first problem, `device-array-error-function` the name of the
function, and `device-array-error-problems` the list of problems. Each
problem has an argument (`problem-argument`), a kind (`problem-kind`),
what was expected and found (`problem-expected`, `problem-found`), and
the history of the value (`problem-history`); `problem-text` gives it as
a phrase.

```scheme
(import (chicken condition)
        array-morphisms-core array-morphisms-grad
        array-morphisms-function array-morphisms-device-array)

(define step
  (make-ssa-function
   (lambda (args) `((s . ,(var+ (cdr (assq 's args)) (cdr (assq 'u args))))))
   donate: '((s . s)) name: 'step))

(define dev (host-device))
(define (put xs label) (device-put (morph-from-list xs '(2) 'f64) dev label: label))
(define s0 (put '(0.0 0.0) "s0"))
(define u (put '(1.0 2.0) "u"))

(ssa-function-call step `((s . ,s0) (u . ,u)))   ; consumes s0
(device-array-free! u)

;; What a call would do with each argument, without running it.
(for-each (lambda (entry)
            (print (cdr (assq 'argument entry)) " "
                   (cdr (assq 'action entry)) ": "
                   (cdr (assq 'reason entry))))
          (ssa-function-check-bindings step `((s . ,s0) (u . ,u))))
;; s rejected: s was consumed by step call 1 (donated to argument s)
;; u rejected: u was freed (put on the device with label "u")

;; The call reports every problem in one condition.
(handle-exceptions e
    (begin
      (print (device-array-error-kind e))       ; => consumed
      (print (device-array-error-function e))   ; => step
      (print (get-condition-property e 'exn 'message))
      (for-each (lambda (p)
                  (print (problem-argument p) " " (problem-kind p) ": " (problem-history p)))
                (device-array-error-problems e)))
  (ssa-function-call step `((s . ,s0) (u . ,u))))
;; step: 2 arguments cannot be used: s was consumed by step call 1
;; (donated to argument s); u was freed (put on the device with label "u").
;; s consumed: put on the device with label "s0"
;; u freed: put on the device with label "u"
```

The kinds of problems:

| Kind | Meaning |
|---|---|
| `consumed` | the device array was donated to an earlier call |
| `freed` | the device array was freed |
| `failed-input` | the device array was written by a call that failed |
| `wrong-device` | the arguments are on several devices, but a call runs on one |
| `no-backend` | the arguments are on a device that no registered backend runs this function on, or the backend did not take the function's plan |
| `loop` | `ssa-function-loop` was called without what a loop needs (donated outputs, `until:` or `steps:`, an `until` output that is donated) |
| `loop-limit` | a loop reached `max-steps:` |

A backend may add kinds of its own; the GPU backend adds `lent-input`
(see its README). Messages name the function, its arguments and the
history of each value in the words the program used, such as labels and
call numbers; they never contain internal ids or printed objects.

`ssa-function-check-bindings` gives, without running, one association
list per argument: `argument`, `value` (`host-array` or
`device-array`), `device`, `history` (or `#f` for a host array) and
`action`. The action is `bound` (used where it is), `uploaded` (a host
array copied to the call's device), `consumed` (a device array donated
to the call) or `rejected`, with a `reason`. `ssa-function-calls` gives
the number of calls of a function so far, the number that histories
use.

### Keeping the host and the device in step

A device array holds its own copy of a value. These rules say when a
change made on one side is seen on the other:

- **`device-put` copies.** Changing the host array afterwards does not
  change the device array.
- **Arrays from the closure.** An array that the build procedure takes
  from its own closure, rather than from its arguments, is a constant of
  the program. The host reads it in place on every call, so a change
  made to it in place is seen by the next call. A device copies it on the
  first call and reads that copy until another array takes its place.
  The GPU backend checks, on each call, the closure arrays of at most
  4096 bytes against the copy it made; one changed in place is copied
  again, with a warning once per plan. A change made in place to a larger closure
  array is not seen on the device. Pass an array that changes between
  calls as an argument.
- **Host arrays and calls in flight.** On the host, every call finishes
  before it returns, so a host array bound to a call can be changed at
  once. On another device, the backend says when a call has finished
  reading its host-array arguments. The GPU backend copies an ordinary
  host array before the call returns; a pinned vector must stay
  unchanged until the call's completion is ready.
- **Host outputs are reused.** A host array that a call returns lives in
  the specialization's buffers and is overwritten by its next call.
  Device arrays and array futures are not.
- **Tracing on the arguments.** A function made with
  `trace-with-arguments?: #t` builds its expression on the first call's
  argument arrays. A device array on another device has no contents on
  the host to trace on, so a call that compiles a new specialization of
  such a function refuses one, with a message that names the arguments. Bind the host arrays for
  the first call of each argument shape, and device arrays from then
  on. Device arrays on the host device are traced on their contents.

```scheme
(import srfi-4
        array-morphisms-core array-morphisms-grad
        array-morphisms-function array-morphisms-device-array)

(define dev (host-device))

(define data (f64vector 1.0 2.0))
(define x (device-put (make-morphism data #(2) 'f64) dev))
(f64vector-set! data 0 10.0)
(morph->list (device-get x))              ; => (1.0 2.0): device-put copied

;; scale is taken from the closure, not from the arguments.
(define scale-data (f64vector 2.0 2.0))
(define scale (make-morphism scale-data #(2) 'f64))
(define f
  (make-ssa-function
   (lambda (args) `((y . ,(var* (cdr (assq 'x args)) (make-var scale #f)))))
   name: 'f))
(define (y-of x)
  (let-values (((outs grads) (ssa-function-call f `((x . ,x)))))
    (morph->list (cdr (assq 'y outs)))))
(y-of x)                                  ; => (2.0 4.0)
(f64vector-set! scale-data 0 3.0)         ; changed in place
(y-of x)                                  ; the host reads it in place: => (3.0 4.0)

;; A function traced on its arguments takes device arrays of the host.
(define g
  (make-ssa-function
   (lambda (args) `((y . ,(var+ (cdr (assq 'x args)) (cdr (assq 'x args))))))
   trace-with-arguments?: #t name: 'g))
(let-values (((outs grads) (ssa-function-call g `((x . ,x)))))
  (morph->list (cdr (assq 'y outs))))     ; => (2.0 4.0)
```

### For backend authors

A device is a Yasos object. A backend makes its own device objects and
implements on them `device?`, `device-name` (and, for messages,
`device-label`, which defaults to the name) and six operations on
storage, the device's own representation of an array's elements:
`device-storage-upload`, `device-storage-zeros`,
`device-storage-download`, `device-storage-download-async`,
`device-storage-copy` and `device-storage-release!`. The stand-in device
in `tests/test-device-array.scm` is a short, complete example.

A device backend (`make-device-backend` in `array-morphisms-segop`) that
takes device arrays names its device with `device:` and sets
`residency?: #t`. Its `execute` then receives a third argument, a call
request, which lists the device arrays bound, the outputs to keep and
fetch, the donations and, for a loop, a device loop; the record
definitions in `segop.scm` describe each field. The backend returns kept
outputs as device arrays made with `make-device-array`, fetched ones as
futures made with `make-array-future`, and sets the request's completion
when the call has not finished.

- **`current-device-backend`** is the parameter that holds the backend
  that runs the replay plans compiled from now on, or `#f` for the host.
  `register-device-backend!` sets it, and `parameterize` sets it for a
  part of a program only. A call runs on a device only when this backend
  takes device arrays and runs on that device; otherwise device arrays of
  that device are a `no-backend` problem.
- **`device-array-written-by!`** records that work queued outside a
  compiled call, such as an optimizer's update, writes a live device
  array in place. Reading the array then waits for that work.

```scheme
(import array-morphisms-core array-morphisms-device-array
        (only array-morphisms-segop current-device-backend))

(current-device-backend)        ; => #f: calls run on the host

;; A completion for work that updates a device array in place.  Here
;; the work is a flag that waiting sets.
(define finished #f)
(define update
  (make-completion "an optimizer step" (host-device)
                   (lambda () finished)                  ; ready?, without waiting
                   (lambda () (set! finished #t))))      ; waits for the work
(define p (device-put (morph-from-list '(1.0 2.0) '(2) 'f64) (host-device) label: "params"))
(device-array-written-by! p update)
(ready? p)                      ; => #f
(morph->list (device-get p))    ; waits for the update first; => (1.0 2.0)
(ready? p)                      ; => #t
```

## Segmented Operations

Between the SSA program and its replay plan, element-wise bindings are
represented as *segmented operations* (segops,
`array-morphisms-segop`). A segop has:

- an iteration space, a vector of extents;
- operands, each an array with its layout (dtype, shape, strides, offset)
  and an *index map* from iteration coordinates to the array's index;
- a *body*, a symbolic expression computing one output element, such as
  `(relu (in 0))` or `(add (mul (in 0) (in 1)) (in 2))`; `(cast f32 e)`
  rounds a value as storing it in an f32 array would;
- the Scheme function it was lowered from, used to execute it on the host.

There are five kinds: `seg-map` (element-wise maps, possibly with several
outputs), `seg-reduce` (reductions, with a combine spec giving the operator,
neutral element, accumulator precision and summation order), `seg-scan`
(scans along the last dimension of the space, with a combine spec, an
optional seed, and inclusive or exclusive results), `seg-reduce-by-index`
(each point's value combined into the destination element its map
selects, starting from initial values; points that meet at one element
combine in row-major order) and `seg-lib` (named library operations, such
as an index function run on the host).
Index maps cover identities, broadcasts, transposes, slices, reshapes
(with `floordiv` and `mod`) and padded reads (with a guard and a fill
value). An index expression `(in k)` is the value of input `k` at the
current point, used as an index: such an *indirect* map reads an array at
positions held in another array, as a gather does. A map's `miss` field
says what happens where its guard fails: `fill` reads the fill value,
`error` signals an error, and `skip` (for a reduction's destination) drops
the point. Indirect maps have no linear form, so they are not fused.
Bodies and maps are data, so a code generator can read them and
compile a kernel.

The segop abstractions are inspired by and follow the design of the
Futhark compiler [1, 2]. Futhark's internal representation expresses
parallel code as segmented operations (`SegMap`, `SegRed`, `SegScan` and
others) over an iteration space, and `seg-map`, `seg-reduce` and
`seg-scan` take their structure from `SegMap`, `SegRed` and `SegScan`. The fusion of a map into the reduction that
reads it, with the map's value kept as an extra output when other code
needs it, follows Futhark's *redomap* construct [3].

The ops a body can name come from the *scalar-op table*
(`scalar-ops-table.scm`, module `array-morphisms-scalar-ops-table`). Each
entry gives an op's parameters and formula. The combiners of
`array-morphisms-basic-ops` are generated from the same entries
(`array-morphisms-scalar-ops`), and `array-morphisms-crunch` reads the
table at compile time to generate its kernels, so all of them compute the
same formula.

`segop-interpret` executes any `seg-map`, `seg-reduce` or `seg-scan`
directly from its definition. It is slow and is meant for testing.

When a replay plan is compiled, every binding except zero-copy views is
lowered to a segop:

- element-wise ops become a `seg-map` whose inputs are read through
  broadcast maps and their own strides, so transposed views are read in
  place;
- reductions become a `seg-reduce`, whose combine spec records how the
  reduction loop rounds: f32 sums over axis 0 round after every step, sums
  over axis 1 accumulate in double precision, and so on;
- a matrix product `A[M,K] B[K,N]` becomes a `seg-reduce` over `(M N K)` with
  the body `(mul (in 0) (in 1))`; transposed operands are described by their
  strides. Its combine spec sums in the BLAS backend's order when the
  prepared plan calls a kernel, and otherwise in increasing k with a double
  accumulator, as the Scheme loop does. An adjacent element-wise consumer
  (an activation, or a bias add) of the same shape and dtype is fused as
  the reduction's finalize, applied to the stored product
  (`(sigmoid (cast f32 (reduced)))`);
- a scan becomes a `seg-scan` whose space lists the other axes and then
  the scanned one; a reversed scan reads and writes the scanned axis
  from its end;
- materialized views (such as a reshape of a transposed array) become a
  strided copy, a `seg-map` with the body `(in 0)`;
- a gather becomes a `seg-map` over its output whose source map reads the
  indices with `(in 1)`, and a reduction by index a `seg-reduce-by-index`
  over its values (see Gather and Reduce-by-Index);
- the convolution ops become segops over spaces with one dimension per
  loop index: `im2col` is a `seg-map` reading the image through a padded
  map, `col2im` a `seg-reduce` that sums the windows covering each pixel,
  and the forward convolution and its two gradients are contractions like
  the matrix product. They run on the convolution kernels of the BLAS
  backend, which use a buffer for the image columns; the convolutions of a
  plan share these buffers;
- the remaining index functions run on the host through a `seg-lib`.

Each segop is offered to the segop backends in turn. The first one that
accepts it supplies an executor, and the binding becomes an `ri-segop`
instruction. The backends in use are the value of the parameter
`segop-backends`:

```scheme
(import array-morphisms-segop)
(segop-backends)                      ; the backends, in the order tried
(register-segop-backend! b)           ; try b before the others
(register-segop-backend! b '(after registry)) ; or at a given place
(parameterize ((segop-backends (list b)))
  ...)                                ; use only b within this extent
```

Two backends are always present. `registry` runs the patterns that have
kernels: matrix products on the BLAS backend, through prepared GEMM plans,
and element-wise ops, reductions over axis 0 or 1 of a row-major matrix,
scans of row-major arrays and strided copies on the activation backend. `scheme` runs the rest with
Scheme loops, and as a last resort evaluates a segop with the reference
interpreter. Every replay gives the same values, bit for bit, as the
first (traced) run.

A backend added in between can still fall back on the ones after it:
`(select-segop-executor s name)` asks only the backends that follow the
backend called `name`. While a plan is compiled, backends can also share
work across its segops. `segop-plan-property` and
`segop-plan-property-set!` keep values for the plan being compiled, and
`segop-plan-add-finalizer!` adds a procedure that runs once, after the
last segop. An executor can be given as an *executor cell*
(`make-segop-executor-cell`, `segop-executor-cell-executor`), whose
content a finalizer may replace. The code generator uses these to compile
all the kernels of a plan at once, and the convolutions use them to
allocate their shared image-column buffers. A finalizer may return
statistics, which `replay-plan-stats` reports with the plan's own.

The values a replay computes live in the context's buffers. An output that
the traced run produced as a strided view is copied into a buffer that the
plan owns. The next replay overwrites these buffers, so copy an output
that you want to keep across replays. Once the plan is compiled, the
arrays of the traced run are released.

The timing profile (`replay-timing-results`) and `replay-plan-stats` name
each segop instruction by its pattern:

- element-wise: `segop/activation-unary`, `segop/activation-binary`,
  `segop/flat-unary`, `segop/flat-binary`, `segop/bias-broadcast`,
  `segop/flat-ternary`, `segop/flat-broadcast`, and `segop/strided-map` for
  any other layout;
- reductions: `segop/reduce-1d`, `segop/reduce-axis0`, `segop/reduce-axis1`,
  `segop/reduce-rows-1d` (the vector sums of a reduction with a frame, one
  per row) and `segop/reduce-general`. A sum or mean over the leading axes
  of a row-major array of rank 3 or more runs as `segop/reduce-axis0`: it
  adds in the same order and precision as the general loop;
- matrix products: `segop/gemm` (row-major operands), `segop/gemm-strided`
  (transposed or strided operands), `segop/gemm-epilogue` (with an
  epilogue run as a flat kernel), `segop/gemm-epilogue-host` (with an
  epilogue run on the host) and `segop/gemm-batched` (a batched product);
- convolutions: `segop/im2col`, `segop/col2im`, `segop/conv-fwd`,
  `segop/conv-bwd-data` and `segop/conv-bwd-weights`;
- scans: `segop/scan-kernel` (a kernel of the activation backend),
  `segop/scan` (a Scheme loop for the standard ops on f32 and f64) and
  `segop/strided-scan` (any other scan);
- gathers and reductions by index: `segop/gather-rows` (rows along axis
  0 into a row-major output, one block copy per index),
  `segop/reduce-by-index-rows` (`+` of f32 or f64 rows into a row-major
  destination), `segop/gather` and `segop/reduce-by-index` (any other
  layout or op, in the strided loop);
- `segop/strided-copy` for materialized views, `segop/host-index-fn` for index
  functions run on the host, and `segop/interpreted`;
- generated kernels, with the code generator of `array-morphisms-crunch`:
  `segop/codegen-map`, `segop/codegen-red`, `segop/codegen-epilogue`,
  `segop/codegen-scan`, `segop/codegen-gather` and
  `segop/codegen-reduce-by-index` (gathers and reductions by index; the
  rows kernels and the strided loops then run only without the code
  generator).

`replay-plan-stats` also reports `conv-scratch-bytes`, the size of the
image-column buffers that the plan's convolutions share.

## Scans

A scan computes running results along one axis: element `r` of the
output combines the elements `0` to `r` of its line.

```scheme
(morph-scan op m axis #!key exclusive? reverse? init neutral)
(morph-cumsum m axis ...)     ; (morph-scan 'sum m axis ...)
(morph-cumprod m axis ...)    ; (morph-scan 'prod m axis ...)
```

- `op` is `sum`, `prod`, `max`, `min`, or a combining expression (below).
- `exclusive?: #t` shifts the results by one position: element `r`
  combines the elements before `r`, and element 0 is `init` or the
  neutral element (0, 1, or the lowest or highest value of the dtype).
- `reverse?: #t` scans from the last element down to the first.
- `init` is an array with the shape of `m` without the scanned axis: the
  value each line starts from.

Each output is the previous output combined with one more element and
rounded to the result's dtype, exactly as a loop over the elements in
order computes it. The first output is the first element itself, so a
first element `-0.0` or NaN is kept. `max` replaces the running value
only by a greater element, so a NaN after the first element is passed
over; `min` likewise.

### Your own combining step

A combining expression `(lambda (a b) e)` gives the step: `a` is the
value so far and `b` the next element. `e` uses the ops of the scalar-op
table, numbers, `cast`, and `if` with a comparison (`<`, `>`, `<=`, `>=`,
`=`) as its test:

```scheme
;; an exponential moving sum: out[r] = 0.9 * out[r-1] + x[r]
(morph-scan '(lambda (a b) (+ (* a 0.9) b)) x 1)
```

`e` is computed in double precision and rounded to the result's dtype
after every step; `(cast f32 ...)` rounds an intermediate value. The
elements are combined in order, so `e` does not need to be associative.
An exclusive scan with an expression needs `init` or `neutral:`.

An expression may have more than two variables. `aux:` then gives one
array of the operand's shape per extra variable, and at each step the
variable holds that array's element at the same position:

```scheme
;; a linear recurrence: out[r] = x[r] + c[r] * out[r-1]
(morph-scan '(lambda (a b c) (+ b (* c a))) x 1 aux: (list c))
```

`morph-scan/fn` (`array-morphisms-lift`) takes the step as a procedure of
two morphisms instead, and turns it into an expression:

```scheme
(import array-morphisms-lift)
(morph-scan/fn (lambda (acc x) (morph+ (morph* acc k) x)) m 0 init: m0)  ; k a one-element array
```

The procedure may use element-wise ops of its two arguments and of
one-element constants. Each intermediate result is rounded as storing it
would round it, so the scan gives the values of applying the procedure
step by step. A procedure that does something else (`morph-map`, a
reduction, an array captured from outside) signals the `lift-unsupported`
condition. A step that adds or multiplies its two arguments becomes the
`sum` or `prod` scan.

`batch-scan` (`array-morphisms-batch-ops`) uses `morph-scan/fn` along the
batch axis: the result is one scan, with as many nodes for any batch
size. When the step cannot be turned into an expression, or `init` is not
an array of one element's shape and dtype, it runs `batch-scan/slices`,
which applies the step to each slice and stacks the results; that version
also runs in compiled SSA graphs, with as many nodes as elements.

### Gradients

`ssa-vjp` differentiates `sum` scans: the gradient of the scanned array is
the scan of the incoming gradient in the opposite direction, and that of
`init` is the incoming gradient summed along the axis, in the same order as
the step-by-step program adds it.

`prod`, `max` and `min` scans have gradients too:

- **prod:** the gradient of element k is the product of the elements
  before it times a sum over the later outputs, computed as a recurrence
  from the end of the line. No element is divided by, so zeros in the
  scanned array give exact gradients.
- **max** and **min:** each element receives the incoming gradient of the
  outputs that hold its value. When two elements are equal, the earlier
  one keeps the running value and gets the gradient, and a NaN after the
  first element gets none, as in the forward scan. An infinite incoming
  gradient can give NaN at the elements that hold no output.

The gradients are the exact formulas, computed in order; they can differ
in the last bits from those of the step-by-step program, which adds the
same terms in another order. `var-scan` (`array-morphisms-grad`) gives
the same gradients for `backward!`. Scans with an expression have no
gradient; using one on a trainable parameter is an error.

### Execution

Scans are never fused with their neighbours. A replay runs each scan on
the first of these that applies:

- a kernel of the activation backend (`segop/scan-kernel`), for the
  standard ops on row-major f32 or f64 arrays; the crunch backends have
  one;
- a kernel generated by the code generator of `array-morphisms-crunch`
  (`segop/codegen-scan`), for expressions, strided arrays and integer
  dtypes, with the lines split across threads;
- Scheme loops (`segop/scan`, `segop/strided-scan`).

All of them give the same values. Measured on f32 and f64 cumulative sums
of up to 1024 x 4096 elements, the crunch kernel runs about 30 to 125 times
faster than the Scheme loop; for an exponential moving sum, a generated
kernel runs 250 to 1000 times faster than the Scheme loop.

## Gather and Reduce-by-Index

A gather reads an array at positions held in another array; a reduction
by index combines values into the positions an index array names. They
give embeddings, the selection of each row's target class, per-group sums
and message passing.

```scheme
(morph-gather m indices #!key (axis 0) (batch-dims 0) (mode 'error) (fill 0))
(morph-gather-along m indices axis #!key (mode 'error) (fill 0))
(morph-reduce-by-index op dest indices values
                       #!key (axis 0) (batch-dims 0) (mode 'error) (order 'sequential))
(morph-reduce-by-index-along op dest indices values axis
                             #!key (mode 'error) (order 'sequential))
```

- `morph-gather` has NumPy's `take` semantics with TensorFlow's
  `batch_dims`: the output has the axes of `m` before `axis`, then the
  axes of `indices` after the batch axes, then the axes of `m` after
  `axis`. An embedding lookup is `(morph-gather table ids)`.
- `morph-gather-along` has `take_along_axis` semantics: `indices` has the
  rank of `m` and the output its shape. The logit of each row's target is
  `(morph-gather-along logits targets -1)`, with `targets` of shape `[N 1]`.
- `morph-reduce-by-index` is the transpose of `morph-gather`: each element
  of `values` is combined with `op` (`+`, `*`, `max` or `min`) into the
  element of `dest` that the gather would read at its position. With `+`
  it is a scatter-add. `morph-reduce-by-index-along` is the transpose of
  `morph-gather-along`.

Indices are arrays of dtype `s32`, `s64`, `f32` or `f64`; a float index
must hold an integer, so float tensors can serve as indices. Negative
indices are out of range. An index out of range is an error, unless the
mode says otherwise: a gather in mode `fill` reads `fill` there, and a
reduction in mode `skip` drops the value.

The values that meet at one element combine in the row-major order of
their positions (order `sequential`), each step rounded to the result
dtype, so the result is the same on every run and in every executor.

Gradients: `var-gather`, `var-gather-along`, `var-reduce-by-index` and
`var-reduce-by-index-along` in `array-morphisms-grad`, and `ssa-vjp`. The
gradient of a gather is the reduction by index with `+` of the output
gradient into zeros of the source's shape; for a reduction with `+`, the
gradient of `dest` is the output gradient and that of `values` its gather.
Indices get no gradient (they may be given as a variable or an array).
Reductions with `*`, `max` or `min` have no gradient.

In a replay plan the indices are read from their buffer at every run, so
an SSA function whose indices are an argument uses the indices of each
call. With the code generator of `array-morphisms-crunch` registered,
gathers and reductions by index run as generated kernels, with the same
results; the rows kernels and the strided loops belong to the Scheme
backend. Gathers and reductions by
index are fusion barriers. `morph-lift`
lifts them: indices with a frame into a shared table give one gather,
and other framed operands become more batch axes.

## Frame Lifting

`array-morphisms-lift` applies a function to every cell of a frame as one
computation:

```scheme
(import array-morphisms-lift)

;; x [F B D]: each cell is a [B D] matrix; W and b are shared by every cell
(define y (morph-lift (lambda (xc) (morph-tanh-am (morph+ (morph-matmul xc W) b)))
                      2 x))   ; cell rank 2 -> y [F B D]
```

`(morph-lift fn cell-ranks arg ...)` takes the rank of the cells that
`fn` expects, one per argument or one for all. The leading axes of an
argument, beyond its cell rank, are its frame. The longest frame becomes
the result's frame, and every other frame must be a prefix of it. An
argument with a shorter frame is reused along the frame axes it lacks.

`morph-lift` calls `fn` once, on placeholder arrays with the cell shapes,
and widens the expression `fn` builds by the frame:

- element-wise operations stay one element-wise node;
- a reduction becomes one reduction with a frame rank;
- a matrix product becomes one batched matrix product;
- transposes, reshapes, slices, padding, stacks, concatenations and scans
  keep the frame axes in front;
- attention takes the frame as leading axes (up to rank 4 in all), and
  `im2col` and `col2im` fold it into the image axis.

Parts of the expression that use no argument, such as `W` above, are kept
as they are and computed once. So the expression has as many nodes for a
frame of 4 cells as for 64.

Every cell of the result has exactly the values that `fn` gives for that
cell stored in an array of its own: elements, reductions and products are
computed in the same order and precision.

`fn` must only build expressions from the placeholders; it must not read
their values. When `fn` uses an operation that has no widening rule (such
as `morph-matvec`), `morph-lift` signals a condition. `lift-unsupported?`
recognizes it, and `lift-unsupported-op` gives the operation's name.

`batch-map` and `batch-zip` (`array-morphisms-batch-ops`) use
`morph-lift`. When it cannot lift their function, they fall back to
`batch-map/slices` and `batch-zip/slices`, which apply the function to
each element slice and stack the results.

### Training lifted computations

`var-lift` (`array-morphisms-grad`) is the gradient-tracking form:

```scheme
(define y (var-lift (lambda (xc) (morph-tanh-am (morph+ (morph-matmul xc (var-value W))
                                                        (var-value b))))
                    2 x-var))
```

`ssa-vjp` derives the gradients of lifted computations; nanograd's
`am-training-step/ssa` uses it. Each cell of a framed value gets exactly
the gradient that the cell's own program would give.

An array shared by every cell, such as `W`, gets the sum of the cells'
gradients. The lifted program adds them in a different order than adding
up per-cell gradients would, so the two results agree only up to
rounding.

`backward!` does not differentiate through `var-lift`. It signals an error
that names `am-training-step/ssa`.

### Performance

Measured in f32, a lifted layer `tanh(x W + b)` with frames of 8 to 64
cells:

- **Forward pass:** 6 to 17 times faster than slice-and-stack.
- **Training step on the SSA path:** faster than one program per cell by
  1.7 to 3 times on microBLAS, 2.4 to 4.7 times on system BLAS and 17 to
  37 times on crunch.

For the attention of the transformer benchmark, lifting over the heads
beats the per-head loop when the code generator of `array-morphisms-crunch`
is on: 16 against 26 ms per step. Without the code generator it is slower
(154 against 83 ms), because the copies that regroup the heads then run in
host loops.

## Examples

### Layer Normalization

```scheme
(define (layer-norm x eps)
  (let* ((mean (morph-reduce 'mean x '(0)))
         (centered (morph- x mean))
         (variance (morph-reduce 'mean 
                               (morph* centered centered) 
                               '(0)))
         (std (morph-sqrt (morph+ variance 
                                  (morph-from-list 
                                    (make-list (vector-ref 
                                                (get-morphism-shape x) 1) 
                                               eps)
                                    (list (vector-ref 
                                           (get-morphism-shape x) 1))
                                    'f64)))))
    (morph/ centered std)))
```

### Signal Downsampling Pipeline

```scheme
(define (downsample-pipeline signal)
  ;; Polyphase downsampling via composed slices
  (let* ((even (morph-slice signal '(0) (get-morphism-shape signal) 2))
         (quarter (morph-slice even '(0) (get-morphism-shape even) 2)))
    ;; Both slices are views; realize computes the result in one pass
    (realize quarter)))
```

### Batched Matrix Operations

```scheme
(import array-morphisms-batch-ops)

;; Stack matrices into a batch
(define batch (morph-stack (list m1 m2 m3) 0))

;; Apply an operation to every batch element, as one computation
(define doubled (batch-map
                   (lambda (m) (morph-map (lambda (x) (* x 2)) m))
                   batch))

;; One batched product: each [M K] element times a shared [K N] matrix
(define products (morph-matmul batch W))

;; Sum over the batch axis
(define summed (batch-reduce 'sum batch))
```

## Requirements

- CHICKEN Scheme 6.0+
- Dependencies: datatype, matchable, random-mtzig, srfi-1, srfi-4, srfi-69
- Optional companion eggs:
  - `array-morphisms-blas`: system-BLAS backend (needs a BLAS library)
  - `array-morphisms-crunch`: crunch-compiled BLAS, convolution and element-wise kernels (needs the `crunch` egg)
  - `array-morphisms-gpu`: OpenCL and CUDA devices and the device backend that runs compiled functions on them

## API Reference

See [CHICKEN Scheme Wiki](https://wiki.call-cc.org/) for full documentation.

Key modules:
- `array-morphisms-core` - Core data types and utilities
- `array-morphisms-scalar-ops-table` - The scalar-op table (op formulas, as data)
- `array-morphisms-scalar-ops` - Combiners and expressions of the scalar ops
- `array-morphisms-segop` - Segmented operations: index maps, bodies, interpreter, backends
- `array-morphisms-basic-ops` - Arithmetic and transcendental operations, scans, gathers and reductions by index
- `array-morphisms-structural-ops` - Reshape, transpose, slice, stack
- `array-morphisms-realization` - Materialization and execution
- `array-morphisms-context` - Memory reuse contexts
- `array-morphisms-batch-ops` - Batch operations and combinators
- `array-morphisms-lift` - Frame lifting (`morph-lift`) and scans with a procedure as step (`morph-scan/fn`)
- `array-morphisms-blas-exec` - BLAS backend records, registration and dispatch
- `array-morphisms-micro-blas-backend` - Default dependency-free BLAS backend
- `array-morphisms-activation-exec` - Element-wise kernel backend records and registration
- `array-morphisms-grad` - Reverse-mode automatic differentiation over morphisms
- `array-morphisms-grad-check` - Numerical gradient checking
- `array-morphisms-ssa` - SSA compilation of training graphs, VJP and replay
- `array-morphisms-function` - Compiled functions with named arguments, outputs and gradients
- `array-morphisms-device-array` - Devices, device arrays, array futures, completions and location errors

## License

LGPL-3

## Acknowledgments

- Inspired by the Mathematics of Arrays (MoA) formalism by Lenore Mullin
- Segmented operations and map-reduce fusion modeled on the Futhark
  compiler (https://futhark-lang.org), by Troels Henriksen, Cosmin Oancea
  and colleagues at DIKU, University of Copenhagen
- Category-theoretic model from functional programming research
- Buffer reuse patterns from the stream fusion and buffer optimization literature

## References

1. T. Henriksen, N. G. Serup, M. Elsman, F. Henglein and C. E. Oancea.
   Futhark: Purely Functional GPU-Programming with Nested Parallelism and
   In-Place Array Updates. In *Proceedings of the 38th ACM SIGPLAN
   Conference on Programming Language Design and Implementation (PLDI)*,
   2017.
2. T. Henriksen, F. Thorøe, M. Elsman and C. E. Oancea. Incremental
   Flattening for Nested Data Parallelism. In *Proceedings of the 24th ACM
   SIGPLAN Symposium on Principles and Practice of Parallel Programming
   (PPoPP)*, 2019.
3. T. Henriksen, K. F. Larsen and C. E. Oancea. Design and GPGPU
   Performance of Futhark's Redomap Construct. In *Proceedings of the 3rd
   ACM SIGPLAN International Workshop on Libraries, Languages, and
   Compilers for Array Programming (ARRAY)*, 2016.
