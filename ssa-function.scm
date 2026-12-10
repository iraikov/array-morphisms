;;;; ssa-function.scm - compiled differentiable functions
;;;
;;; An SSA function is a computation on arrays that is compiled once
;;; and then evaluated many times.  It has named arguments and named
;;; outputs, and it can also return the gradients of its outputs with
;;; respect to some of its arguments.
;;;
;;;   (define f
;;;     (make-ssa-function
;;;      (lambda (args)                     ; alist: name -> morph-variable
;;;        (let ((h (var-matmul (cdr (assq 'x args)) (cdr (assq 'w args)))))
;;;          `((loss . ,(var-mean (var* h h)))
;;;            (h . ,(var-stop-gradient h)))))
;;;      wrt: '(w) loss: 'loss))
;;;
;;;   (ssa-function-call f `((x . ,x-array) (w . ,w-array)))
;;;     => two values: the outputs, an alist from output names to arrays,
;;;        and the gradients, an alist from the names in wrt to arrays
;;;
;;; The build procedure receives one variable per argument and returns an
;;; association list of named outputs (variables or morphisms).  It is
;;; called on placeholder arrays, which hold no meaningful values, so it
;;; must build expressions from its arguments without reading them.
;;;
;;; Specializations.  The first call with a given set of argument names,
;;; shapes and dtypes builds the expression, compiles it to an SSA program
;;; (with ssa-vjp when gradients are wanted) and runs it once through a
;;; morphism context of its own to trace its buffer use; later calls with
;;; the same arguments replay the compiled plan.  A call with other shapes
;;; builds and compiles another specialization.  Each specialization keeps
;;; its program and its buffer pool.
;;;
;;; Binding.  Every call binds every argument to an array: the program
;;; constant that stands for the argument is replaced by it.  Parameters
;;; are arguments like any other, so the same function runs with other
;;; parameter values (for example an averaged copy) without compiling
;;; again.  An argument array is used in place when it is row-major and
;;; not a buffer of a morphism context; otherwise it is first copied into
;;; a buffer that the specialization keeps for that argument.  Arrays the
;;; build procedure takes from its own closure, rather than from its
;;; arguments, stay constants of the program and are read in place on
;;; every call.
;;;
;;; Gradients.  With WRT, the gradients are those of the scalar output
;;; named by LOSS (seeded with 1), plus, for every output named in
;;; COTANGENTS, the vector-Jacobian product with the array given for that
;;; output at the call.  An argument in WRT that no gradient reaches gets
;;; zeros.  Values passed through var-stop-gradient carry no gradient.
;;;
;;; Lifetime.  Output and gradient arrays live in the specialization's
;;; buffer pool and are overwritten by its next call; pass copy?: #t to
;;; receive fresh copies.
;;;
;;; Contexts.  By default each specialization owns a morphism context.  A
;;; function made with context: CTX runs in CTX instead, and so has one
;;; specialization only: a call with other argument shapes is an error.
;;;
;;; Tracing on the arguments.  With trace-with-arguments?: #t the first
;;; call of a specialization builds the expression on the argument arrays
;;; themselves, not on fresh placeholders.  BUILD may then reach an
;;; argument through its own closure as well as through its variable, as
;;; a model whose layers hold their parameters does: an array passed as an
;;; argument is the same program constant wherever the expression uses
;;; it.

(module array-morphisms-function

  (make-ssa-function
   ssa-function?
   ssa-function-name
   ssa-function-call
   ssa-function-specializations
   ssa-function-specialization
   ssa-function-stats
   ssa-function-forget!)

  (import scheme
          (chicken base)
          (chicken format)
          (only (scheme time) current-jiffy jiffies-per-second)
          (only srfi-1 filter filter-map find any every delete iota take
                list-index)
          (only srfi-69 make-hash-table hash-table-ref/default hash-table-set!)
          datatype
          array-morphisms-core
          array-morphisms-context
          (only array-morphisms-grad make-var var-value morph-variable?)
          array-morphisms-ssa)

  ;;; ================================================================
  ;;; Records
  ;;; ================================================================

  (define-record-type ssa-function
    (%make-ssa-function name build wrt loss cotangents max-specializations context
                        trace-with-arguments? specs)
    ssa-function?
    (name ssa-function-name)
    (build ssa-function-build)
    (wrt ssa-function-wrt)                 ; procedure: name -> boolean
    (loss ssa-function-loss)               ; output name or #f
    (cotangents ssa-function-cotangents)   ; list of output names, or all
    (max-specializations ssa-function-max-specializations)
    (context ssa-function-context)         ; a morphism context or #f
    (trace-with-arguments? ssa-function-trace-with-arguments?)
    (specs ssa-function-specs ssa-function-specs-set!))  ; most recent first

  ;; One compiled specialization.
  ;;   key        ((name shape dtype) ...) sorted by name
  ;;   program    the SSA program
  ;;   ctx        its morphism context
  ;;   arg-cids   ((name . cid-or-#f) ...); #f for an argument the
  ;;              program does not read
  ;;   seed-cids  ((output-name . cid) ...), the cotangent constants
  ;;   outputs    ((name . position) ...) into the program's outputs
  ;;   grads      ((name . position-or-zeros) ...): a position, or a
  ;;              zero array for an argument no gradient reaches
  ;;   staging    hash table name -> row-major array used to copy
  ;;              arguments that cannot be bound in place
  (define-record-type ssa-specialization
    (%make-specialization key wrt-names program ctx arg-cids seed-cids outputs grads staging
                          calls build-ms trace-ms first-replay-ms)
    ssa-specialization?
    (key spec-key)
    (wrt-names spec-wrt-names)
    (program spec-program)
    (ctx spec-ctx)
    (arg-cids spec-arg-cids)
    (seed-cids spec-seed-cids)
    (outputs spec-outputs)
    (grads spec-grads)
    (staging spec-staging)
    (calls spec-calls spec-calls-set!)
    (build-ms spec-build-ms)
    (trace-ms spec-trace-ms spec-trace-ms-set!)
    (first-replay-ms spec-first-replay-ms spec-first-replay-ms-set!))

  ;;; ================================================================
  ;;; Construction
  ;;; ================================================================

  (define (make-ssa-function build #!key (wrt '()) (loss #f) (cotangents '())
                             (max-specializations #f) (context #f)
                             (trace-with-arguments? #f) (name 'ssa-function))
    "A compiled function whose expression BUILD makes from its arguments.

     BUILD is a procedure of one argument, an association list from
     argument names (symbols) to morph-variables, returning an
     association list from output names to morph-variables or morphisms.

     WRT lists the arguments to differentiate, or is a predicate on
     argument names.  The gradients are those of the scalar output named
     LOSS, plus the vector-Jacobian products of the outputs named in
     COTANGENTS with the arrays given for them at each call; COTANGENTS
     may also be the symbol all, for every output.  With WRT empty, no
     gradients are computed.  A predicate WRT is consulted on every call,
     and the set of arguments it selects is part of what identifies a
     specialization.

     MAX-SPECIALIZATIONS, when a number, bounds the specializations kept;
     the least recently used one is dropped first.  CONTEXT, when given,
     is the morphism context the function runs in; the function then has
     a single specialization.  With TRACE-WITH-ARGUMENTS? true, the
     expression is built on the first call's argument arrays rather than
     on placeholders, so that BUILD may also reach arguments through its
     closure."
    (let ((wrt? (cond ((procedure? wrt) wrt)
                      ((list? wrt) (lambda (n) (and (memq n wrt) #t)))
                      (else (error 'make-ssa-function "wrt must be a list or a predicate" wrt)))))
      (unless (or (eq? cotangents 'all)
                  (and (list? cotangents) (every symbol? cotangents)))
        (error 'make-ssa-function "cotangents must be a list of output names or all" cotangents))
      (%make-ssa-function name build wrt? loss cotangents max-specializations context
                          trace-with-arguments? '())))

  ;;; ================================================================
  ;;; Helpers
  ;;; ================================================================

  (define (now-ms) (/ (* 1000.0 (current-jiffy)) (jiffies-per-second)))

  (define (shape-list m) (vector->list (morph-shape m)))

  (define (zero-array shape dtype)
    (let* ((n (shape-size (list->vector shape)))
           (v (allocate-typed-vector dtype n))
           (zero (if (memq dtype '(f32 f64)) 0.0 0)))
      (do ((i 0 (+ i 1))) ((= i n))
        (typed-vector-set! v dtype i zero))
      (make-morphism v shape dtype)))

  (define (binding-key bindings)
    (sort-by-name
     (map (lambda (b)
            (let ((m (cdr b)))
              (unless (concrete-array? m)
                (error 'ssa-function-call "an argument must be a concrete array" (car b)))
              (list (car b) (shape-list m) (morph-dtype m))))
          bindings)))

  (define (sort-by-name entries)
    ;; Insertion sort by the symbol name of the first element.
    (let insert-all ((xs entries) (acc '()))
      (if (null? xs)
          acc
          (insert-all (cdr xs)
                      (let insert ((x (car xs)) (acc acc))
                        (cond ((null? acc) (list x))
                              ((string<? (symbol->string (car x)) (symbol->string (caar acc)))
                               (cons x acc))
                              (else (cons (car acc) (insert x (cdr acc))))))))))

  (define (as-variable v)
    (cond ((morph-variable? v) v)
          ((array-morphism? v) (make-var v #f))
          (else (error 'make-ssa-function "an output must be a variable or a morphism" v))))

  (define (alist-position key alist)
    (list-index (lambda (e) (eq? (car e) key)) alist))

  ;;; ================================================================
  ;;; Compiling a specialization
  ;;; ================================================================

  (define (trace-arrays f key bindings)
    ;; The arrays the expression is built on, in key order: fresh zero
    ;; arrays, or with trace-with-arguments? the bound arrays themselves
    ;; when they are row-major and not already used by another argument.
    (let loop ((key key) (seen '()) (acc '()))
      (if (null? key)
          (reverse acc)
          (let* ((k (car key))
                 (m (cdr (assq (car k) bindings)))
                 (id (concrete-alloc-id m))
                 (use? (and (ssa-function-trace-with-arguments? f)
                            (concrete-row-major? m)
                            (not (memv id seen)))))
            (loop (cdr key)
                  (if use? (cons id seen) seen)
                  (cons (cons (car k) (if use? m (zero-array (cadr k) (caddr k)))) acc))))))

  (define (compile-specialization f key wrt-names bindings)
    (let ((ctx (ssa-function-context f)))
      (when (and ctx (not (eq? (context-mode ctx) 'trace)))
        (error 'ssa-function-call "the function's context has already been used"
               (ssa-function-name f))))
    (let* ((t0 (now-ms))
           (wrt? (lambda (n) (and (memq n wrt-names) #t)))
           (placeholders (trace-arrays f key bindings))
           (arg-vars (map (lambda (p)
                            (cons (car p) (make-var (cdr p) (wrt? (car p)))))
                          placeholders))
           (outs (let ((o ((ssa-function-build f) arg-vars)))
                   (unless (and (list? o) (every pair? o) (pair? o))
                     (error 'make-ssa-function "build must return a non-empty alist of outputs" o))
                   (map (lambda (e) (cons (car e) (as-variable (cdr e)))) o)))
           (out-names (map car outs))
           (loss (ssa-function-loss f))
           (cots (let ((c (ssa-function-cotangents f)))
                   (if (eq? c 'all) out-names c)))
           (_ (begin
                (when (and loss (not (memq loss out-names)))
                  (error 'make-ssa-function "the loss is not an output" loss out-names))
                (for-each (lambda (c)
                            (unless (memq c out-names)
                              (error 'make-ssa-function "a cotangent output is not an output" c)))
                          cots)))
           (fwd (morphism-to-ssa (map cdr outs)))
           (fwd-vals (ssa-program-outputs fwd))
           (arg-cids (map (lambda (p)
                            (let ((v (ssa-constant-id fwd (cdr p))))
                              (cons (car p) (and v (ssa-value-id v)))))
                          placeholders)))
      (let-values
          (((program outputs grads seed-cids)
            (if (null? wrt-names)
                ;; Forward only: the program's outputs are the outputs in order.
                (values fwd
                        (map (lambda (name i) (cons name i)) out-names (iota (length out-names)))
                        '() '())
                (let* ((params (filter-map (lambda (n)
                                             (let ((cid (cdr (assq n arg-cids))))
                                               (and cid (const-ref cid))))
                                           wrt-names))
                       (param-names (filter (lambda (n) (cdr (assq n arg-cids))) wrt-names))
                       (seed-cids
                        (map (lambda (c)
                               (let* ((m (var-value (cdr (assq c outs))))
                                      (cid (gensym 'cot-)))
                                 (hash-table-set! (ssa-program-constants fwd) cid
                                                  (zero-array (shape-list m) (morph-dtype m)))
                                 (cons c cid)))
                             cots))
                       (seeds (map (lambda (s)
                                     (cons (list-ref fwd-vals (alist-position (car s) outs))
                                           (const-ref (cdr s))))
                                   seed-cids))
                       (loss-val (and loss (list-ref fwd-vals (alist-position loss outs))))
                       (extra-names (filter (lambda (n) (not (eq? n loss))) out-names))
                       (extras (map (lambda (n) (list-ref fwd-vals (alist-position n outs)))
                                    extra-names))
                       (joint (ssa-vjp fwd params loss-val extra-outputs: extras seeds: seeds))
                       (base (if loss 1 0))
                       (np (length params)))
                  (unless (or loss (pair? cots))
                    (error 'make-ssa-function "gradients need a loss or cotangent outputs"))
                  (values joint
                          (append (if loss (list (cons loss 0)) '())
                                  (map (lambda (n i) (cons n (+ base np i)))
                                       extra-names (iota (length extra-names))))
                          (map (lambda (n)
                                 (let ((i (list-index (lambda (p) (eq? p n)) param-names)))
                                   (cons n (if i
                                               (+ base i)
                                               (let ((k (assq n key)))
                                                 (zero-array (cadr k) (caddr k)))))))
                               wrt-names)
                          seed-cids)))))
        (%make-specialization key wrt-names program
                              (or (ssa-function-context f) (make-morphism-context))
                              arg-cids seed-cids outputs grads (make-hash-table) 0
                              (- (now-ms) t0) #f #f))))

  ;;; ================================================================
  ;;; Calling
  ;;; ================================================================

  (define (find-specialization! f key wrt-names bindings)
    ;; The specialization for KEY and WRT-NAMES, moved to the front, or a
    ;; new one.
    (let* ((specs (ssa-function-specs f))
           (hit (find (lambda (s) (and (equal? (spec-key s) key)
                                       (equal? (spec-wrt-names s) wrt-names)))
                      specs)))
      (if hit
          (begin (ssa-function-specs-set! f (cons hit (delete hit specs eq?))) hit)
          (let* ((_ (when (and (ssa-function-context f) (pair? specs))
                      (error 'ssa-function-call
                             "a function with its own context has one specialization; arguments differ"
                             (ssa-function-name f) key (spec-key (car specs)))))
                 (s (compile-specialization f key wrt-names bindings))
                 (specs (cons s specs))
                 (limit (ssa-function-max-specializations f)))
            (ssa-function-specs-set! f (if (and limit (> (length specs) limit))
                                           (take specs limit)
                                           specs))
            s))))

  (define (array-data m)
    (cases array-morphism m
      (concrete-array (data shape strides offset dtype alloc-id batch-axis) data)
      (else #f)))

  (define (pool-buffer? spec m)
    ;; True when the data of M is a buffer of the specialization's pool,
    ;; as an output of an earlier call wrapped anew is.
    (let ((pool (morphism-context-pool (spec-ctx spec)))
          (data (array-data m)))
      (and pool
           (let ((buffers (buffer-pool-buffers pool)))
             (let loop ((i 0))
               (and (< i (vector-length buffers))
                    (or (eq? (vector-ref buffers i) data)
                        (loop (+ i 1)))))))))

  (define (bindable? spec m)
    ;; Row-major at offset 0 and not a buffer of a morphism context.
    (and (concrete-row-major? m) (< (concrete-alloc-id m) 0) (not (pool-buffer? spec m))))

  (define (staged spec name m)
    ;; M itself when it can be bound in place, else a copy of it in the
    ;; specialization's buffer for NAME.
    (if (bindable? spec m)
        m
        (let ((buffer (or (hash-table-ref/default (spec-staging spec) name #f)
                          (let ((b (allocate-typed-vector (morph-dtype m)
                                                          (shape-size (morph-shape m)))))
                            (hash-table-set! (spec-staging spec) name b)
                            b))))
          (copy-concrete-array-into m buffer))))

  (define (ssa-function-call f bindings #!key (cotangents '()) (copy? #f) (into '()))
    "Runs F on BINDINGS, an association list from argument names to
     concrete arrays, and returns two values: an association list from
     output names to arrays, and one from the names of the differentiated
     arguments to their gradients.  COTANGENTS gives an array for every
     output named in the function's cotangents.  The arrays returned are
     overwritten by the next call of the same specialization unless COPY?
     is true.  INTO is an association list from output names to typed
     vectors: those outputs are copied, in row-major order, into the
     given vectors, and are returned as arrays over them."
    (let* ((key (binding-key bindings))
           (wrt-names (filter (ssa-function-wrt f) (map car key)))
           (spec (find-specialization! f key wrt-names bindings))
           (program (spec-program spec))
           (constants (ssa-program-constants program))
           (ctx (spec-ctx spec)))
      ;; Bind the arguments.
      (for-each (lambda (b)
                  (let ((cid (cdr (assq (car b) (spec-arg-cids spec)))))
                    (when cid
                      (hash-table-set! constants cid (staged spec (car b) (cdr b))))))
                bindings)
      ;; Bind the cotangents.
      (for-each (lambda (s)
                  (let ((c (assq (car s) cotangents)))
                    (unless c
                      (error 'ssa-function-call "missing cotangent for output" (car s)))
                    (let ((m (cdr c))
                          (expected (hash-table-ref/default constants (cdr s) #f)))
                      (unless (and (concrete-array? m)
                                   (equal? (morph-shape m) (morph-shape expected))
                                   (eq? (morph-dtype m) (morph-dtype expected)))
                        (error 'ssa-function-call "cotangent shape or dtype differs from its output"
                               (car s)))
                      (hash-table-set! constants (cdr s) (staged spec (car s) m)))))
                (spec-seed-cids spec))
      (let* ((mode (context-mode ctx))
             (t0 (now-ms))
             (results (list->vector (ssa-realize/ctx ctx program)))
             (dt (- (now-ms) t0)))
        (unless (eq? mode 'replay)
          (finalize-context! ctx))
        (reset-context! ctx)
        (cond ((not (spec-trace-ms spec)) (spec-trace-ms-set! spec dt))
              ((not (spec-first-replay-ms spec)) (spec-first-replay-ms-set! spec dt)))
        (spec-calls-set! spec (+ 1 (spec-calls spec)))
        (let ((result (lambda (m) (if copy? (copy-concrete-array m) m))))
          (values (map (lambda (o)
                         (let ((m (vector-ref results (cdr o)))
                               (dest (assq (car o) into)))
                           (cons (car o)
                                 (if dest
                                     (copy-concrete-array-into m (cdr dest))
                                     (result m)))))
                       (spec-outputs spec))
                  (map (lambda (g)
                         (cons (car g) (if (integer? (cdr g))
                                           (result (vector-ref results (cdr g)))
                                           (cdr g))))
                       (spec-grads spec)))))))

  ;;; ================================================================
  ;;; Inspection
  ;;; ================================================================

  (define (ssa-function-specializations f)
    "The argument signatures of F's specializations, most recently used
     first: for each, a list of (name shape dtype)."
    (map spec-key (ssa-function-specs f)))

  (define (ssa-function-specialization f bindings)
    "A description of the specialization of F that a call with BINDINGS
     would use, or #f when no call with these argument names, shapes and
     dtypes has compiled one yet.  It does not change which
     specialization is the most recently used.  The description is an
     association list:
       (program . p), the SSA program the call runs;
       (arguments (name . cid) ...), the program constant bound to each
          argument, or #f for an argument the program does not read;
       (outputs (name . k) ...), each output's index k in the program's
          outputs;
       (gradients (name . g) ...), for each differentiated argument, the
          index of its gradient in the program's outputs, or the zero
          array returned for an argument that no gradient reaches;
       (loss . name), the loss output, or #f."
    (let* ((key (binding-key bindings))
           (wrt-names (filter (ssa-function-wrt f) (map car key)))
           (s (find (lambda (s) (and (equal? (spec-key s) key)
                                     (equal? (spec-wrt-names s) wrt-names)))
                    (ssa-function-specs f))))
      (and s
           `((program . ,(spec-program s))
             (arguments . ,(spec-arg-cids s))
             (outputs . ,(spec-outputs s))
             (gradients . ,(spec-grads s))
             (loss . ,(and (pair? wrt-names) (ssa-function-loss f)))))))

  (define (ssa-function-stats f)
    "One association list per specialization of F, most recently used
     first: key, calls, build-ms (building and compiling the program),
     trace-ms (the first call), first-replay-ms (the second call, which
     compiles the replay plan), plan (replay-plan-stats, once the plan
     exists), wrt (the arguments differentiated) and unused (the
     arguments the program does not read), memory (the context-stats
     of the specialization's morphism context, once it has been called
     twice: bytes, the size of its buffer pool, and allocated-bytes, the
     memory its first call allocated, one buffer per value)."
    (map (lambda (s)
           `((key . ,(spec-key s))
             (wrt . ,(spec-wrt-names s))
             (unused . ,(filter-map (lambda (a) (and (not (cdr a)) (car a))) (spec-arg-cids s)))
             (calls . ,(spec-calls s))
             (build-ms . ,(spec-build-ms s))
             (trace-ms . ,(spec-trace-ms s))
             (first-replay-ms . ,(spec-first-replay-ms s))
             (plan . ,(and (ssa-program-replay-plan (spec-program s))
                           (replay-plan-stats (spec-program s))))
             (memory . ,(context-stats (spec-ctx s)))))
         (ssa-function-specs f)))

  (define (ssa-function-forget! f)
    "Drops all specializations of F; the next call compiles again.  A
     function made with its own context cannot compile again, since the
     context keeps the buffer plan of its first program."
    (ssa-function-specs-set! f '()))

  ) ;; end module
