;;; array-morphisms-context.scm
;;;
;;; Memory Reuse Integration
;;;
;;; Two-phase trace/replay execution context for amortising buffer
;;; allocations across repeated inferences.
;;;
;;; Usage:
;;;   (define ctx (make-morphism-context))
;;;   (realize/ctx ctx morphism)          ; trace run
;;;   (finalize-context! ctx)             ; lifetime analysis + buffer plan
;;;   (reset-context! ctx)
;;;   (realize/ctx ctx morphism)          ; replay run (reuses buffers)
;;;
;;; The buffers of the trace run (one per allocation) and of the pool
;;; are allocated outside the garbage-collected heap
;;; (allocate-nongc-typed-vector, allocate-uncommitted-typed-vector).  The
;;; trace run of a large program allocates far more than its pool; in the
;;; heap, it would grow the heap for good, and the copying collector would
;;; keep a second space of the same size.  Outside it, the trace buffers
;;; are freed once they become garbage.  A dry trace (context-dry-set!)
;;; records the same allocations without computing, in buffers it never
;;; writes.

(module array-morphisms-context

  (;; Context lifecycle
   make-morphism-context
   realize/ctx
   finalize-context!
   reset-context!

   ;; Inspection
   context-mode
   context-dry?
   context-dry-set!
   context-stats
   context-counter
   print-context-plan

   ;; Output pinning
   context-pin-output!

   ;; Multi-output realization
   realize-segop/ctx

   ;; Pool accessors (for replay-plan compilation)
   morphism-context-pool
   buffer-pool-assignment
   buffer-pool-buffers
   buffer-pool-dtypes
   buffer-pool-sizes
   context-alloc->pool-idx

   ;; Stable identity (GC-safe gensym, for use as hash table key)
   morphism-context-id)

  (import scheme chicken.base chicken.format chicken.port)
  (import (only srfi-1 iota fold every filter find))
  (import srfi-4 srfi-69)
  (import array-morphisms-core)
  (import array-morphisms-realization)

  ;; Mutable-cell and stack utilities (plain define files, kept private
  ;; to this module).
  (include "box.scm")
  (include "stack.scm")

  ;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
  ;;; Record Types
  ;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

  ;; One entry per non-zero-copy allocation recorded during the trace phase.
  ;; last-use is initialised to id (birth) and updated during lifetime analysis.
  ;; kind is 'normal or 'output-pinned; pinned allocs have last-use extended to n-1.
  (define-record allocation-rec id dtype size shape last-use inputs kind)

  ;; Immutable buffer pool created by finalize-context!.
  ;;   buffers    - #(typed-vector ...)  one physical buffer per logical slot
  ;;   dtypes     - #(symbol ...)        dtype of each logical buffer
  ;;   assignment - #(buf-id ...)        alloc-id -> buf-id
  ;;   sizes      - #(count ...)         buf-id -> max element count
  (define-record buffer-pool buffers dtypes assignment sizes)

  ;; Mutable state threaded through the greedy interval scheduling loop.
  ;;   active      - alist: dtype -> list of (buf-id . end), live buffers
  ;;   free        - alist: dtype -> list of (buf-id . max-size), reclaimable
  ;;   buf-info    - list of (buf-id dtype max-size), most recent first
  ;;   next-buf-id - id to assign to the next fresh logical buffer
  (define-record-type allocator-state
    (%make-allocator-state active free buf-info next-buf-id)
    allocator-state?
    (active      allocator-state-active      allocator-state-active-set!)
    (free        allocator-state-free        allocator-state-free-set!)
    (buf-info    allocator-state-buf-info    allocator-state-buf-info-set!)
    (next-buf-id allocator-state-next-buf-id allocator-state-next-buf-id-set!))

  ;; Mutable execution context.
  ;;   mode    - symbol 'trace or 'replay
  ;;   allocs  - list (grows during trace, cons-prepended), then vector after finalize
  ;;   pool    - #f during trace, buffer-pool after finalize
  ;;   counter - integer; incremented once per non-zero-copy allocation
  ;;   dry     - #t when the trace records allocations without computing
  ;;
  ;; Use define-record-type to give the raw constructor a private name,
  ;; allowing the public make-morphism-context to be a 0-arg wrapper.
  (define-record-type morphism-context
    (%make-morphism-context id mode allocs pool counter dry)
    morphism-context?
    (id      morphism-context-id)
    (mode    morphism-context-mode    morphism-context-mode-set!)
    (allocs  morphism-context-allocs  morphism-context-allocs-set!)
    (pool    morphism-context-pool    morphism-context-pool-set!)
    (counter morphism-context-counter morphism-context-counter-set!)
    (dry     morphism-context-dry     morphism-context-dry-set!))

  ;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
  ;;; Context Creation
  ;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

  (define (make-morphism-context)
    "Create a fresh trace-mode execution context."
    (%make-morphism-context (gensym 'ctx) 'trace '() #f 0 #f))

  ;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
  ;;; Dispatch Vector Construction
  ;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

  ;; Builds the opaque #(mode next-id! record! get-buf! dry?) vector stored
  ;; in current-morphism-context.  Called fresh on each realize/ctx
  ;; invocation so that the mode symbol is always current.
  (define (make-context-vector ctx)

    (vector
     ;; slot 0: mode symbol - captured by value at call time
     (morphism-context-mode ctx)

     ;; slot 1: next-id! - returns current counter then increments
     (lambda ()
       (let ((id (morphism-context-counter ctx)))
         (morphism-context-counter-set! ctx (+ id 1))
         id))

     ;; slot 2: record! - prepend a new allocation-rec to the allocs list
     (lambda (alloc-id dtype size shape input-ids)
       (let ((rec (make-allocation-rec alloc-id dtype size shape
                                       alloc-id   ; last-use = birth initially
                                       input-ids
                                       'normal)))  ; kind
         (morphism-context-allocs-set!
          ctx (cons rec (morphism-context-allocs ctx)))))

     ;; slot 3: get-buf! - retrieve workspace buffer from pool
     (lambda (alloc-id dtype size)
       (get-workspace-buffer (morphism-context-pool ctx)
                             alloc-id dtype size))

     ;; slot 4: dry? - #t in a trace that records without computing
     (and (eq? (morphism-context-mode ctx) 'trace) (morphism-context-dry ctx))))

  ;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
  ;;; Public API
  ;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

  (define (realize/ctx ctx m)
    "Realize morphism m with context ctx active.
    On the first call (trace mode) allocations are recorded.
    After finalize-context! subsequent calls replay into workspace buffers.
    The caller must call reset-context! before each replay run."
    (parameterize ((current-morphism-context (make-context-vector ctx)))
      (realize m)))

  (define (finalize-context! ctx)
    "Analyse the recorded trace, compute buffer lifetimes, run greedy
    interval scheduling, and install a buffer pool.  After this call
    context mode switches to 'replay."
    (unless (eq? (morphism-context-mode ctx) 'trace)
      (error "finalize-context!: context is not in trace mode"))
    (let* ((allocs-list (reverse (morphism-context-allocs ctx)))
           (n           (length allocs-list))
           (allocs-vec  (list->vector allocs-list)))
      ;; Step 1: dependency-driven lifetime extension
      (compute-last-uses! allocs-vec)
      ;; Step 2: extend output-pinned allocations to end-of-program
      (do ((i 0 (+ i 1)))
          ((= i n))
        (let ((rec (vector-ref allocs-vec i)))
          (when (eq? (allocation-rec-kind rec) 'output-pinned)
            (allocation-rec-last-use-set! rec (- n 1)))))
      ;; Step 3: greedy interval scheduling
      (let ((pool (allocate-buffers allocs-vec n)))
        (morphism-context-allocs-set! ctx allocs-vec)
        (morphism-context-pool-set!   ctx pool)
        (morphism-context-mode-set!   ctx 'replay))))

  (define (reset-context! ctx)
    "Reset counter to 0 for a fresh replay run.
    Must only be called in replay mode (after finalize-context!)."
    (unless (eq? (morphism-context-mode ctx) 'replay)
      (error "reset-context!: context is not in replay mode"))
    (morphism-context-counter-set! ctx 0))

  (define (context-mode ctx)
    "Return the current mode: 'trace or 'replay."
    (morphism-context-mode ctx))

  (define (context-dry? ctx)
    "True when the trace of ctx is dry: see context-dry-set!."
    (morphism-context-dry ctx))

  (define (context-dry-set! ctx dry?)
    "Make the trace of ctx dry (dry? true) or computing.  A dry trace
    records the same allocations, in the same order, as a computing one,
    so that it gives the same buffer pool and replay plan, but computes
    nothing: its buffers are zero vectors that are never written
    (allocate-uncommitted-typed-vector), so they cost no memory, and the
    arrays it returns hold zeros.  Use it when the trace's values are not
    needed.  The context must be in trace mode."
    (unless (eq? (morphism-context-mode ctx) 'trace)
      (error "context-dry-set!: context is not in trace mode"))
    (morphism-context-dry-set! ctx (and dry? #t)))

  (define (context-stats ctx)
    "Return an alist of statistics about the context."
    (let* ((mode   (morphism-context-mode ctx))
           (allocs (morphism-context-allocs ctx))
           (n      (if (vector? allocs)
                       (vector-length allocs)
                       (length allocs))))
      (case mode
        ((trace)
         `((mode . trace) (allocations . ,n)))
        ((replay)
         (let* ((pool   (morphism-context-pool ctx))
                (n-bufs (vector-length (buffer-pool-buffers pool))))
           `((mode . replay)
             (allocations . ,n)
             (buffers . ,n-bufs)
             (bytes . ,(pool-bytes pool))
             (allocated-bytes . ,(allocated-bytes allocs)))))
        (else `((mode . ,mode))))))

  ;; The size in bytes of one element of DTYPE.
  (define (element-bytes dtype)
    (case dtype
      ((f64 s64 u64) 8)
      ((f32 s32 u32) 4)
      ((s16 u16) 2)
      (else 1)))

  ;; Total size in bytes of the pool's buffers.
  (define (pool-bytes pool)
    (let ((dtypes (buffer-pool-dtypes pool)) (sizes (buffer-pool-sizes pool)))
      (let loop ((i 0) (total 0))
        (if (= i (vector-length sizes))
            total
            (loop (+ i 1)
                  (+ total (* (vector-ref sizes i) (element-bytes (vector-ref dtypes i)))))))))

  ;; Total size in bytes of the recorded allocations: the memory the
  ;; trace run allocated, every allocation in a buffer of its own.
  (define (allocated-bytes allocs)
    (let loop ((i 0) (total 0))
      (if (= i (vector-length allocs))
          total
          (let ((rec (vector-ref allocs i)))
            (loop (+ i 1)
                  (+ total (* (allocation-rec-size rec)
                              (element-bytes (allocation-rec-dtype rec)))))))))

  (define (realize-segop/ctx ctx inputs outs run!)
    "Realize a computation with several outputs through context ctx.
    inputs are the concrete arrays it reads and outs a list of (shape .
    dtype), one per output.  Each output takes the next allocation id and
    its buffer: a fresh one in trace mode, the pool's in replay mode.  In
    trace mode each allocation is recorded as reading the inputs and the
    earlier outputs, so that no output shares a buffer with an input or
    with another output.  (run! bufs) then fills the buffers, except in a
    dry trace; the result is the list of row-major concrete arrays."
    (let* ((mode      (morphism-context-mode ctx))
           (dry?      (and (eq? mode 'trace) (morphism-context-dry ctx)))
           (input-ids (map get-allocation-id inputs)))
      (let loop ((outs outs) (prev-ids '()) (arrs '()) (bufs '()))
        (if (null? outs)
            (let ((bufs (reverse bufs)))
              (unless dry? (run! bufs))
              (reverse arrs))
            (let* ((shape (caar outs))
                   (dtype (cdar outs))
                   (size  (shape-size shape))
                   (id    (morphism-context-counter ctx))
                   (buf   (case mode
                            ((trace)  (if dry?
                                          (allocate-uncommitted-typed-vector dtype size)
                                          (allocate-nongc-typed-vector dtype size)))
                            ((replay) (get-workspace-buffer (morphism-context-pool ctx)
                                                            id dtype size))
                            (else (error "realize-segop/ctx: unknown mode" mode)))))
              (morphism-context-counter-set! ctx (+ id 1))
              (when (eq? mode 'trace)
                (morphism-context-allocs-set!
                 ctx (cons (make-allocation-rec id dtype size shape id
                                                (append input-ids prev-ids) 'normal)
                           (morphism-context-allocs ctx))))
              (loop (cdr outs) (cons id prev-ids)
                    (cons (concrete-array buf shape (compute-strides shape) 0 dtype id -1) arrs)
                    (cons buf bufs)))))))

  (define (context-counter ctx)
    "Return the current allocation counter.
    Incremented once per non-zero-copy realize/ctx call; unchanged for zero-copy views."
    (morphism-context-counter ctx))

  (define (context-pin-output! ctx alloc-id)
    "Mark alloc-id as output-pinned.  During finalize-context! its last-use
    will be extended to n-1 so the greedy allocator never reuses its buffer slot
    within a single program run.  Must be called in trace mode."
    (unless (eq? (morphism-context-mode ctx) 'trace)
      (error "context-pin-output!: context must be in trace mode" alloc-id))
    (let ((rec (find (lambda (r) (= (allocation-rec-id r) alloc-id))
                     (morphism-context-allocs ctx))))
      (unless rec
        (error "context-pin-output!: alloc-id not found" alloc-id))
      (allocation-rec-kind-set! rec 'output-pinned)))

  (define (context-alloc->pool-idx ctx alloc-id)
    "Return the physical buffer slot (pool-idx) for alloc-id.
    The context must be in replay mode (finalize-context! already called)."
    (let ((pool (morphism-context-pool ctx)))
      (unless pool
        (error "context-alloc->pool-idx: context not finalized" alloc-id))
      (let ((assignment (buffer-pool-assignment pool)))
        (when (>= alloc-id (vector-length assignment))
          (error "context-alloc->pool-idx: alloc-id out of range"
                 `((alloc-id ,alloc-id)
                   (pool-size ,(vector-length assignment)))))
        (vector-ref assignment alloc-id))))

  (define (print-context-plan ctx)
    "Print a human-readable allocation plan for debugging."
    (let ((allocs (morphism-context-allocs ctx))
          (pool   (morphism-context-pool ctx)))
      (display "=== Context Plan ===") (newline)
      (if (not (vector? allocs))
          (begin (display "(trace not yet finalized)") (newline))
          (begin
            (display (string-append "Allocations: "
                                    (number->string (vector-length allocs))))
            (newline)
            (when pool
              (display (string-append "Buffers:     "
                                      (number->string
                                       (vector-length
                                        (buffer-pool-buffers pool)))))
              (newline)
              (newline)
              (display "alloc  dtype  size  born  dies  buf  kind           inputs") (newline)
              (display "-----  -----  ----  ----  ----  ---  ----           ------") (newline)
              (do ((i 0 (+ i 1)))
                  ((= i (vector-length allocs)))
                (let* ((rec    (vector-ref allocs i))
                       (buf-id (vector-ref (buffer-pool-assignment pool) i)))
                  (display
                   (string-append
                    (number->string (allocation-rec-id rec)) "  "
                    (symbol->string (allocation-rec-dtype rec)) "  "
                    (number->string (allocation-rec-size rec)) "  "
                    (number->string (allocation-rec-id rec)) "  "
                    (number->string (allocation-rec-last-use rec)) "  "
                    (number->string buf-id) "  "
                    (symbol->string (allocation-rec-kind rec)) "  "
                    (with-output-to-string (lambda ()
                                            (write (allocation-rec-inputs rec))))))
                  (newline))))))))

  ;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
  ;;; Workspace Buffer Retrieval
  ;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

  (define (get-workspace-buffer pool alloc-id dtype size)
    "Return the pre-allocated workspace typed-vector for alloc-id.
    The buffer's dtype must match and its capacity must be >= size."
    (let* ((assignment (buffer-pool-assignment pool))
           (buffers    (buffer-pool-buffers    pool))
           (dtypes     (buffer-pool-dtypes     pool))
           (sizes      (buffer-pool-sizes      pool)))
      (when (>= alloc-id (vector-length assignment))
        (error "get-workspace-buffer: alloc-id out of range"
               `((alloc-id ,alloc-id)
                 (pool-size ,(vector-length assignment)))))
      (let* ((buf-id    (vector-ref assignment alloc-id))
             (buf-dtype (vector-ref dtypes buf-id))
             (buf-size  (vector-ref sizes  buf-id)))
        (unless (eq? buf-dtype dtype)
          (error "get-workspace-buffer: dtype mismatch"
                 `((alloc-id ,alloc-id) (expected ,dtype) (got ,buf-dtype))))
        (unless (>= buf-size size)
          (error "get-workspace-buffer: buffer too small"
                 `((alloc-id ,alloc-id) (need ,size) (have ,buf-size))))
        (vector-ref buffers buf-id))))

  ;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
  ;;; Lifetime Analysis
  ;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

  (define (compute-last-uses! allocs-vec)
    "Forward scan: for each allocation i, extend last-use of each of its
    inputs to at least i.  Inputs with id -1 (external user arrays) are
    ignored -- their lifetime is managed by the caller."
    (let ((n (vector-length allocs-vec)))
      (do ((i 0 (+ i 1)))
          ((= i n))
        (for-each
         (lambda (inp-id)
           (when (>= inp-id 0)
             (let ((inp (vector-ref allocs-vec inp-id)))
               (when (> i (allocation-rec-last-use inp))
                 (allocation-rec-last-use-set! inp i)))))
         (allocation-rec-inputs (vector-ref allocs-vec i))))))

  ;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;
  ;;; Greedy Buffer Allocation (Interval Scheduling)
  ;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;;

  ;; Process allocations in birth order.  For each dtype, maintain:
  ;;   active - list of (buf-id . end-time) for live buffers
  ;;   free   - list of (buf-id . max-size) for expired and reclaimable buffers
  ;;
  ;; Buffers are never shared across dtypes.

  ;; active alist helpers: (dtype -> list of (buf-id . end))
  (define (active-get active dtype)
    (let ((p (assq dtype active)))
      (if p (cdr p) '())))

  (define (active-set active dtype entries)
    (cons (cons dtype entries)
          (filter (lambda (p) (not (eq? (car p) dtype))) active)))

  ;; free alist helpers: (dtype -> list of (buf-id . max-size))
  (define (free-get free dtype)
    (let ((p (assq dtype free)))
      (if p (cdr p) '())))

  (define (free-set free dtype entries)
    (cons (cons dtype entries)
          (filter (lambda (p) (not (eq? (car p) dtype))) free)))

  ;; Look up the recorded max size of logical buffer bid, or 0 if unknown.
  (define (buf-info-max-size st bid)
    (let ((r (find (lambda (x) (= (car x) bid))
                   (allocator-state-buf-info st))))
      (if r (caddr r) 0)))

  ;; Move expired buffers of dtype into the dtype's free list, then
  ;; retain only the still-live buffers on the active list.
  (define (expire-buffers! st dtype i)
    (let* ((active     (allocator-state-active st))
           (dtype-active (active-get active dtype))
           (still-live  (filter (lambda (e) (>= (cdr e) i)) dtype-active))
           (expired     (filter (lambda (e) (<  (cdr e) i)) dtype-active)))
      ;; Accumulate the expired entries onto the free list
      (let ((dtype-free (list->stack (free-get (allocator-state-free st) dtype))))
        (for-each
         (lambda (e)
           ;; e = (buf-id . end)
           (stack-push! dtype-free
                        (cons (car e) (buf-info-max-size st (car e)))))
         expired)
        (allocator-state-free-set!
         st (free-set (allocator-state-free st) dtype (stack->list dtype-free))))
      (allocator-state-active-set!
       st (active-set active dtype still-live))))

  ;; Find the smallest free same-dtype buffer with capacity >= size,
  ;; remove it from the free list, and grow its recorded max size if
  ;; needed.  Returns the buf-id, or #f when no reusable buffer exists.
  (define (take-reusable-buffer! st dtype size)
    (let* ((dtype-free (free-get (allocator-state-free st) dtype))
           (reusable   (fold (lambda (e best)
                               (if (and (>= (cdr e) size)
                                        (or (not best) (< (cdr e) (cdr best))))
                                   e
                                   best))
                             #f dtype-free)))
      (and reusable
           (let ((bid (car reusable)))
             ;; Update max-size in buf-info if current size is larger
             (allocator-state-buf-info-set!
              st
              (map (lambda (x)
                     (if (= (car x) bid)
                         (list bid (cadr x) (max (caddr x) size))
                         x))
                   (allocator-state-buf-info st)))
             ;; Remove the buffer from the dtype's free list
             (allocator-state-free-set!
              st
              (free-set (allocator-state-free st) dtype
                        (filter (lambda (e) (not (= (car e) bid)))
                                dtype-free)))
             bid))))

  ;; Allocate a new logical slot for dtype and return its buf-id.
  (define (allocate-fresh-buffer! st dtype size)
    (let ((bid (allocator-state-next-buf-id st)))
      (allocator-state-next-buf-id-set! st (+ bid 1))
      (allocator-state-buf-info-set!
       st (cons (list bid dtype size) (allocator-state-buf-info st)))
      bid))

  ;; Mark buffer bid as live for dtype with end-of-interval `end`.
  (define (activate-buffer! st dtype bid end)
    (allocator-state-active-set!
     st
     (active-set (allocator-state-active st) dtype
                 (cons (cons bid end)
                       (active-get (allocator-state-active st) dtype)))))

  ;; Build the immutable pool from the recorded buffer metadata.
  (define (build-buffer-pool st assignment)
    (let* ((num-bufs    (allocator-state-next-buf-id st))
           (sizes-vec   (make-vector num-bufs 0))
           (dtypes-vec  (make-vector num-bufs 'f64))
           (buffers-vec (make-vector num-bufs #f)))

      (for-each (lambda (info)
                  (let ((bid (car info)) (dtype (cadr info)) (sz (caddr info)))
                    (vector-set! sizes-vec  bid sz)
                    (vector-set! dtypes-vec bid dtype)))
                (allocator-state-buf-info st))

      ;; Allocate physical typed vectors.  Their memory is committed when
      ;; a replay on the host first writes them, so a pool whose plan runs
      ;; on another device costs no host memory.
      (do ((i 0 (+ i 1)))
          ((= i num-bufs))
        (vector-set! buffers-vec i
                     (allocate-uncommitted-typed-vector (vector-ref dtypes-vec i)
                                                        (vector-ref sizes-vec  i))))

      (make-buffer-pool buffers-vec dtypes-vec assignment sizes-vec)))

  (define (allocate-buffers allocs-vec n)
    "Greedy interval graph colouring by birth order, dtype-aware.
    Returns a buffer-pool record."
    (let ((assignment (make-vector n -1))
          (st         (%make-allocator-state '() '() '() 0)))
      (do ((i 0 (+ i 1)))
          ((= i n))
        (let* ((rec   (vector-ref allocs-vec i))
               (dtype (allocation-rec-dtype rec))
               (size  (allocation-rec-size  rec))
               (end   (allocation-rec-last-use rec)))
          (expire-buffers! st dtype i)
          (let ((bid (take-reusable-buffer! st dtype size)))
            (if bid
                (begin
                  (vector-set! assignment i bid)
                  (activate-buffer! st dtype bid end))
                (let ((new-bid (allocate-fresh-buffer! st dtype size)))
                  (vector-set! assignment i new-bid)
                  (activate-buffer! st dtype new-bid end))))))
      (build-buffer-pool st assignment)))

) ;; end module
