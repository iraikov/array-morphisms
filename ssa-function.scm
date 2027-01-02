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
;;;      wrt: '(w) scalar-output: 'loss))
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
;;; arguments, stay constants of the program.  On the host they are read in
;;; place on every call.  On another device, the backend may copy such an
;;; array to the device on the first call and read that copy until another
;;; array takes its place, so a change made to it in place after that call
;;; is not seen there; pass an array that changes between calls as an
;;; argument.
;;;
;;; Gradients.  With WRT, the gradients are those of the scalar output
;;; named by SCALAR-OUTPUT (seeded with 1), plus, for every output named in
;;; COTANGENTS, the vector-Jacobian product with the array given for that
;;; output at the call.  An argument in WRT that no gradient reaches gets
;;; zeros.  Values passed through var-stop-gradient carry no gradient.
;;;
;;; Lifetime.  Output and gradient arrays live in the specialization's
;;; buffer pool and are overwritten by its next call; pass copy?: #t to
;;; receive fresh copies.
;;;
;;; Device arrays.  An argument may also be bound to a device array (see
;;; device-array.scm).  The call then runs on that array's device: on the
;;; host, device arrays bind their contents; on another device, through
;;; the device backend registered for it, which reads them in place.  The
;;; arguments of one call must all be on one device.  keep: names the
;;; outputs returned as device arrays and fetch: the outputs returned as
;;; array futures, copies to the host that the caller takes when it needs
;;; them.  ssa-function-call/async returns every output and gradient as a
;;; device array or a future, with a completion, and does not wait.
;;;
;;; Donation.  donate: declares pairs (output . argument): the output may
;;; be written into the memory of the device array bound to the argument,
;;; which the call then consumes; using it afterwards is an error that
;;; names the call.  A donated output is always returned as a device
;;; array.
;;;
;;; Observed outputs.  observe: lists outputs that the build procedure
;;; returns but that are computed only by calls that ask for them with
;;; observe:.  Such a call uses a specialization of its own.
;;;
;;; Loops.  ssa-function-loop calls a function again and again, each
;;; call's donated outputs becoming the next call's arguments, until an
;;; output the function computes says to stop or for a given number of
;;; iterations.  With until:, the loop runs a variant of the function in
;;; which every donated output keeps its argument's value once the stop
;;; condition holds, so that an iteration after the stop changes nothing.
;;; On a device whose backend runs loops, the iterations after the first
;;; run there, in one call that carries a device loop (see
;;; make-device-loop), with a variant that keeps every output, donated or
;;; not, as the last counted iteration left it.
;;;
;;; Location errors.  A call checks every binding before it runs.  A
;;; device array that was consumed, freed or written by a failed call,
;;; arguments on several devices, and a device that no backend runs on
;;; are reported together in one device-array condition (see
;;; device-array.scm) that names each argument and its value's history.
;;; ssa-function-check-bindings reports the same without running.
;;;
;;; Dry traces.  The first call of a specialization that runs on another
;;; device traces on the host, on placeholders, only to record the buffer
;;; plan; its values are thrown away.  That trace is dry: it records the
;;; same allocations and replay plan as a computing trace but computes
;;; nothing and commits no memory for its buffers (see context-dry-set!).
;;; The parameter dry-trace controls this: #t (the default) for the calls
;;; on another device, #f never (the environment variable AM_DRY_TRACE=0
;;; sets this default), and always for every first call, a host call then
;;; replaying the plan to compute its results.
;;;
;;; Updates.  update: gives a procedure that builds more outputs from the
;;; arguments and the gradients, such as an optimizer's step.  Each
;;; specialization appends those expressions to its forward and backward
;;; program, so that one call computes the gradients and uses them, and
;;; the gradients never leave the program.  The update's outputs are
;;; usually donated to the arguments they replace (the parameters, an
;;; optimizer's state), and update-arguments: names the arguments only the
;;; update reads.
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
;;; it.  A device array on another device has no contents on the host to
;;; trace on, so a call that traces such a function signals an error when
;;; it binds one: bind the host arrays for the first call of each argument
;;; shape, and device arrays from then on.

(module array-morphisms-function

  (make-ssa-function
   ssa-function?
   ssa-function-name
   ssa-function-scalar-output
   ssa-function-trace-with-arguments?
   ssa-function-call
   ssa-function-call/async
   ssa-function-prepare!
   ssa-function-memory
   ssa-function-loop
   ssa-function-loop-function
   ssa-function-check-bindings
   ssa-function-calls
   ssa-function-specializations
   ssa-function-specialization
   ssa-function-stats
   ssa-function-forget!
   ssa-function-plan-summary
   ssa-function-warning-handler
   dry-trace)

  (import scheme
          (chicken base)
          (chicken format)
          (only (chicken string) string-intersperse)
          (only (chicken process-context) get-environment-variable)
          (only (scheme time) current-jiffy jiffies-per-second)
          (only (chicken sort) sort)
          (only srfi-1 filter filter-map find any every delete iota take
                list-index delete-duplicates remove)
          (only srfi-69 make-hash-table hash-table-ref/default hash-table-set!)
          (only srfi-4 s64vector f32vector? f64vector? s32vector? s64vector? u32vector? u64vector?
                f32vector-length f64vector-length s32vector-length s64vector-length
                u32vector-length u64vector-length f32vector-ref f64vector-ref s32vector-ref
                s64vector-ref u32vector-ref u64vector-ref)
          (only (scheme base) exact-integer? make-parameter)
          datatype
          array-morphisms-core
          array-morphisms-context
          (only array-morphisms-grad make-var var-value morph-variable? var-where)
          array-morphisms-ssa
          (only array-morphisms-segop current-device-backend device-backend-device
                device-backend-residency? make-call-request call-request-completion
                call-request-function call-request-call call-request-bindings
                call-request-donations current-call-request
                make-device-loop device-loop-form device-loop-iterations)
          (only (chicken condition) handle-exceptions condition? condition-predicate condition-property-accessor abort)
          array-morphisms-device-array)

  ;;; ================================================================
  ;;; Records
  ;;; ================================================================

  (define-record-type ssa-function
    (%make-ssa-function name build wrt scalar-output cotangents max-specializations context
                        trace-with-arguments? specs donate observe calls loop-fns
                        update update-arguments update-fusion donation-warned)
    ssa-function?
    (name ssa-function-name)
    (build ssa-function-build)
    (wrt ssa-function-wrt)                 ; procedure: name -> boolean
    (scalar-output ssa-function-scalar-output) ; output name or #f
    (cotangents ssa-function-cotangents)   ; list of output names, or all
    (max-specializations ssa-function-max-specializations)
    (context ssa-function-context)         ; a morphism context or #f
    (trace-with-arguments? ssa-function-trace-with-arguments?)
    (specs ssa-function-specs ssa-function-specs-set!)   ; most recent first
    (donate ssa-function-donate)           ; ((output . argument) ...)
    (observe ssa-function-observe)         ; output names computed only on request
    (calls ssa-function-calls ssa-function-calls-set!)   ; calls so far
    (loop-fns ssa-function-loop-fns ssa-function-loop-fns-set!)  ; ((until . frozen function) ...)
    (update ssa-function-update)           ; procedure or #f
    (update-arguments ssa-function-update-arguments)  ; names only the update reads
    (update-fusion ssa-function-update-fusion)   ; fusion policy of the update's part
    ;; donated outputs already warned about (see warn-donation-copy!)
    (donation-warned ssa-function-donation-warned ssa-function-donation-warned-set!))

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
  ;;   observed   the observed outputs this specialization computes
  ;;   donation   #(moved ((reason . count) ...) ((output . bytes) ...)):
  ;;              on the host device, how many donated outputs took over
  ;;              their buffers, how many were copied, by reason (see
  ;;              donation-move), and for each output moved, the bytes its
  ;;              memory holds beyond its elements
  (define-record-type ssa-specialization
    (%make-specialization key wrt-names program ctx arg-cids seed-cids outputs grads staging
                          calls build-ms trace-ms first-replay-ms observed trace donation)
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
    (first-replay-ms spec-first-replay-ms spec-first-replay-ms-set!)
    (observed spec-observed)
    (trace spec-trace spec-trace-set!)
    (donation spec-donation spec-donation-set!))

  ;;; ================================================================
  ;;; Construction
  ;;; ================================================================

  (define (make-ssa-function build #!key (wrt '()) (scalar-output #f) (cotangents '())
                             (max-specializations #f) (context #f)
                             (trace-with-arguments? #f) (name 'ssa-function)
                             (donate '()) (observe '()) (update #f) (update-arguments '())
                             (update-fusion 'native) (loss #f))
    "A compiled function whose expression BUILD makes from its arguments.

     BUILD is a procedure of one argument, an association list from
     argument names (symbols) to morph-variables, returning an
     association list from output names to morph-variables or morphisms.

     WRT lists the arguments to differentiate, or is a predicate on
     argument names.  The gradients are those of the scalar output named
     SCALAR-OUTPUT, seeded with 1, plus the vector-Jacobian products of the outputs named in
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
     closure.  Such a call must then bind host arrays (or device arrays
     on the host): a device array on another device is an error.

     DONATE lists pairs (output . argument): the output may be written
     into the memory of the device array bound to the argument, which the
     call consumes.  The output and the argument must have the same shape
     and dtype, which is checked when a specialization is compiled.
     OBSERVE lists outputs of BUILD computed only by calls that ask for
     them (see ssa-function-call); they get no cotangents.

     UPDATE, when given, is a procedure of two arguments that uses the
     gradients inside the same program, such as an optimizer's update of
     the parameters.  It receives an association list from every
     argument name to its variable (the same variables BUILD receives,
     plus those of UPDATE-ARGUMENTS) and one from the name of every
     differentiated argument to a variable holding its gradient, and it
     returns an association list of more outputs, whose names must differ
     from those of BUILD.  UPDATE-ARGUMENTS lists arguments that only
     UPDATE reads: BUILD does not receive them, and a function traced on
     its arguments may bind them to device arrays on another device.  The
     gradients then stay inside the program: a call returns no
     gradients.  The outputs of UPDATE may be donated like any other.

     UPDATE-FUSION is the fusion policy of the part of the program that
     UPDATE adds (see ssa-program-extend), which adds to the policy in
     effect for pairs within that part: native (the default) fuses them
     when some segop backend would run the fused segop natively, such as
     a code generator that compiles any element-wise map; all fuses every
     legal pair; #t gives the part no policy of its own."
    (let ((wrt? (cond ((procedure? wrt) wrt)
                      ((list? wrt) (lambda (n) (and (memq n wrt) #t)))
                      (else (error 'make-ssa-function "wrt must be a list or a predicate" wrt)))))
      (when loss
        (error 'make-ssa-function
               (sprintf "there is no keyword loss:; name the scalar output whose gradients are wanted with scalar-output: '~a" loss)))
      (unless (or (eq? cotangents 'all)
                  (and (list? cotangents) (every symbol? cotangents)))
        (error 'make-ssa-function "cotangents must be a list of output names or all" cotangents))
      (unless (and (list? donate) (every (lambda (p) (and (pair? p) (symbol? (car p)) (symbol? (cdr p)))) donate))
        (error 'make-ssa-function "donate must be a list of pairs (output . argument)" donate))
      (let ((dup (lambda (xs) (find (lambda (x) (> (length (filter (lambda (y) (eq? x y)) xs)) 1)) xs))))
        (cond ((dup (map car donate))
               => (lambda (o) (error 'make-ssa-function (sprintf "output ~a is donated twice" o))))
              ((dup (map cdr donate))
               => (lambda (a) (error 'make-ssa-function (sprintf "argument ~a receives two donated outputs" a))))))
      (unless (and (list? observe) (every symbol? observe))
        (error 'make-ssa-function "observe must be a list of output names" observe))
      (unless (or (not update) (procedure? update))
        (error 'make-ssa-function "update must be a procedure of the arguments and the gradients" update))
      (unless (and (list? update-arguments) (every symbol? update-arguments))
        (error 'make-ssa-function "update-arguments must be a list of argument names" update-arguments))
      (when (and (pair? update-arguments) (not update))
        (error 'make-ssa-function "update-arguments: names arguments of an update, but no update: is given"))
      (unless (memq update-fusion '(#t all native))
        (error 'make-ssa-function "update-fusion must be #t, all or native" update-fusion))
      (for-each (lambda (o)
                  (when (or (eq? o scalar-output) (and (list? cotangents) (memq o cotangents)))
                    (error 'make-ssa-function
                           (sprintf "observed output ~a cannot be the scalar output or have a cotangent" o)))
                  (when (assq o donate)
                    (error 'make-ssa-function (sprintf "observed output ~a cannot be donated" o))))
                observe)
      (%make-ssa-function name build wrt? scalar-output cotangents max-specializations context
                          trace-with-arguments? '() donate observe 0 '() update update-arguments
                          update-fusion '())))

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

  ;; A zero array that holds no values and is not written: its memory
  ;; is committed only if something writes it.
  (define (stand-in-array shape dtype)
    (make-morphism (allocate-uncommitted-typed-vector dtype (shape-size (list->vector shape)))
                   shape dtype))

  (define dry-trace
    (make-parameter (not (equal? (get-environment-variable "AM_DRY_TRACE") "0"))
                    (lambda (v)
                      (unless (memq v '(#t #f always))
                        (error 'dry-trace "the value must be #t, #f or always" v))
                      v)))

  (define (binding-key bindings)
    (sort-by-name
     (map (lambda (b)
            (let ((m (cdr b)))
              (cond ((device-array? m) (list (car b) (device-array-shape m) (device-array-dtype m)))
                    ((concrete-array? m) (list (car b) (shape-list m) (morph-dtype m)))
                    (else (error 'ssa-function-call
                                 (sprintf "argument ~a must be an array or a device array" (car b)))))))
          bindings)))

  (define (sort-by-name entries)
    ;; Sorts by the symbol name of the first element.  Each name is
    ;; converted to a string once, since symbol->string copies it.
    (map cdr (sort (map (lambda (e) (cons (symbol->string (car e)) e)) entries)
                   (lambda (a b) (string<? (car a) (car b))))))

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
    (when (ssa-function-trace-with-arguments? f)
      ;; Only the update reads its own arguments, through their variables,
      ;; so they may stay on the device.
      (let ((remote (filter (lambda (b)
                              (and (device-array? (cdr b)) (not (host-device? (device-array-device (cdr b))))
                                   (not (memq (car b) (ssa-function-update-arguments f)))))
                            bindings)))
        (when (pair? remote)
          (let ((fname (ssa-function-name f)))
            (device-array-error
             'ssa-function-call fname 'trace-on-device
             (map (lambda (b)
                    (make-problem (car b) 'trace-on-device "an array on the host"
                                  "a device array on another device" (device-array-history-text (cdr b))))
                  remote)
             (sprintf "~a: this call compiles the function for new argument shapes, and the function is traced on its arguments, but ~a bound to device arrays on another device, which have no contents on the host to trace on. Its build may reach those arguments through its own closure as well, so tracing on stand-in arrays would make them constants. Bind the host arrays for the first call of each argument shape, and the device arrays from then on."
                     fname
                     (if (= 1 (length remote))
                         (sprintf "~a is" (car (car remote)))
                         (sprintf "~a are" (string-intersperse (map (lambda (b) (symbol->string (car b))) remote) ", ")))))))))
    (let loop ((key key) (seen '()) (acc '()))
      (if (null? key)
          (reverse acc)
          (let* ((k (car key))
                 (v (cdr (assq (car k) bindings)))
                 ;; A device array on the host is traced on its contents;
                 ;; one on another device always on a placeholder.
                 (m (cond ((not (device-array? v)) v)
                          ((host-device? (device-array-device v)) (device-array-storage v))
                          (else #f)))
                 (id (and m (concrete-alloc-id m)))
                 (use? (and m
                            (ssa-function-trace-with-arguments? f)
                            (concrete-row-major? m)
                            (not (memv id seen)))))
            (loop (cdr key)
                  (if use? (cons id seen) seen)
                  (cons (cons (car k) (if use? m (stand-in-array (cadr k) (caddr k)))) acc))))))

  (define (compile-specialization f key wrt-names bindings observed)
    (let ((ctx (ssa-function-context f)))
      (when (and ctx (not (eq? (context-mode ctx) 'trace)))
        (error 'ssa-function-call "the function's context has already been used"
               (ssa-function-name f))))
    (let* ((t0 (now-ms))
           (wrt? (lambda (n) (and (memq n wrt-names) #t)))
           (placeholders (trace-arrays f key bindings))
           (all-arg-vars (map (lambda (p)
                                (cons (car p) (make-var (cdr p) (wrt? (car p)))))
                              placeholders))
           (update-args (ssa-function-update-arguments f))
           (arg-vars (if (pair? update-args)
                         (filter (lambda (a) (not (memq (car a) update-args))) all-arg-vars)
                         all-arg-vars))
           (outs (let ((o ((ssa-function-build f) arg-vars)))
                   (unless (and (list? o) (every pair? o) (pair? o))
                     (error 'make-ssa-function "build must return a non-empty alist of outputs" o))
                   (unless (ssa-function-update f)
                     (check-declared-names f (map car o) (map car key)))
                   ;; Observed outputs not asked for are left out, and so is
                   ;; every value only they need.
                   (filter-map (lambda (e)
                                 (and (or (not (memq (car e) (ssa-function-observe f)))
                                          (memq (car e) observed))
                                      (cons (car e) (as-variable (cdr e)))))
                               o)))
           (_ (unless (ssa-function-update f) (check-donations f outs key)))
           (out-names (map car outs))
           (scalar (ssa-function-scalar-output f))
           (cots (let ((c (ssa-function-cotangents f)))
                   (if (eq? c 'all) out-names c)))
           (_ (begin
                (when (and scalar (not (memq scalar out-names)))
                  (error 'make-ssa-function "the scalar output is not an output" scalar out-names))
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
                                                  (stand-in-array (shape-list m) (morph-dtype m)))
                                 (cons c cid)))
                             cots))
                       (seeds (map (lambda (s)
                                     (cons (list-ref fwd-vals (alist-position (car s) outs))
                                           (const-ref (cdr s))))
                                   seed-cids))
                       (scalar-val (and scalar (list-ref fwd-vals (alist-position scalar outs))))
                       (extra-names (filter (lambda (n) (not (eq? n scalar))) out-names))
                       (extras (map (lambda (n) (list-ref fwd-vals (alist-position n outs)))
                                    extra-names))
                       ;; With an update, the program is extended
                       ;; after this and fused at its first trace.
                       (joint (if (ssa-function-update f)
                                  (parameterize ((segop-fusion #f))
                                    (ssa-vjp fwd params scalar-val extra-outputs: extras seeds: seeds))
                                  (ssa-vjp fwd params scalar-val extra-outputs: extras seeds: seeds)))
                       (base (if scalar 1 0))
                       (np (length params)))
                  (unless (or scalar (pair? cots))
                    (error 'make-ssa-function "gradients need a scalar output or cotangent outputs"))
                  (values joint
                          (append (if scalar (list (cons scalar 0)) '())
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
        (let-values (((program arg-cids outputs grads)
                      (if (ssa-function-update f)
                          (with-update f key placeholders all-arg-vars outs program outputs grads)
                          (values program arg-cids outputs grads))))
          (%make-specialization key wrt-names program
                                (or (ssa-function-context f) (make-morphism-context))
                                arg-cids seed-cids outputs grads (make-hash-table) 0
                                (- (now-ms) t0) #f #f observed #f (vector 0 '() '()))))))

  (define (with-update f key placeholders arg-vars outs program outputs grads)
    ;; PROGRAM extended with the outputs of F's update, which reads the
    ;; arguments ARG-VARS and the gradients of PROGRAM.  OUTS are the
    ;; outputs of the build, OUTPUTS their positions in PROGRAM and GRADS
    ;; the gradients (positions, or zero arrays).  Returns the new program,
    ;; the argument constants, the positions of every output, and no
    ;; gradients: (values program arg-cids outputs ()).
    (let* ((prog-outs (ssa-program-outputs program))
           ;; Each gradient is a stand-in array that the extension replaces
           ;; by the program's value; a zero gradient is its zero array.
           (grad-arrays (map (lambda (g)
                               (cons (car g)
                                     (if (integer? (cdr g))
                                         (let ((k (assq (car g) key)))
                                           (stand-in-array (cadr k) (caddr k)))
                                         (cdr g))))
                             grads))
           (stand-ins (filter-map (lambda (g a) (and (integer? (cdr g))
                                                     (cons (cdr a) (list-ref prog-outs (cdr g)))))
                                  grads grad-arrays))
           (grad-vars (map (lambda (a) (cons (car a) (make-var (cdr a) #f))) grad-arrays))
           (ups (let ((u ((ssa-function-update f) arg-vars grad-vars)))
                  (unless (and (list? u) (every (lambda (e) (and (pair? e) (symbol? (car e)))) u))
                    (error 'make-ssa-function
                           (sprintf "~a: the update must return an association list of outputs" (ssa-function-name f))))
                  (map (lambda (e) (cons (car e) (as-variable (cdr e)))) u)))
           (clash (filter (lambda (e) (assq (car e) outs)) ups))
           (_ (when (pair? clash)
                (error 'make-ssa-function
                       (sprintf "~a: the update returns ~a, which the build returns too; name the update's outputs otherwise"
                                (ssa-function-name f) (string-join (map (lambda (e) (symbol->string (car e))) clash) ", ")))))
           (all-outs (append outs ups))
           (_ (begin (check-declared-names f (map car all-outs) (map car key))
                     (check-donations f all-outs key)))
           (kept (map (lambda (o) (list-ref prog-outs (cdr o))) outputs))
           (new (ssa-program-extend program (map cdr ups) stand-ins kept (ssa-function-update-fusion f)))
           (arg-cids (map (lambda (p)
                            (let ((v (ssa-constant-id new (cdr p))))
                              (cons (car p) (and v (ssa-value-id v)))))
                          placeholders)))
      (let ((names (append (map car outputs) (map car ups))))
        (values new arg-cids (map cons names (iota (length names))) '()))))

  (define (check-declared-names f out-names arg-names)
    ;; The outputs and arguments named by donate: and observe: exist.
    (for-each (lambda (p)
                (unless (memq (car p) out-names)
                  (error 'make-ssa-function
                         (sprintf "~a: donated output ~a is not an output; the outputs are ~a"
                                  (ssa-function-name f) (car p) out-names)))
                (unless (memq (cdr p) arg-names)
                  (error 'make-ssa-function
                         (sprintf "~a: output ~a is donated to ~a, which is not an argument; the arguments are ~a"
                                  (ssa-function-name f) (car p) (cdr p) arg-names))))
              (ssa-function-donate f))
    (for-each (lambda (o)
                (unless (memq o out-names)
                  (error 'make-ssa-function
                         (sprintf "~a: observed output ~a is not an output; the outputs are ~a"
                                  (ssa-function-name f) o out-names))))
              (ssa-function-observe f)))

  (define (check-donations f outs key)
    ;; Each donated output has the shape and dtype of its argument.
    (let ((bad (filter-map
                (lambda (p)
                  (let* ((m (var-value (cdr (assq (car p) outs))))
                         (k (assq (cdr p) key))
                         (out-text (sprintf "~a ~a" (morph-dtype m) (shape-list m)))
                         (arg-text (sprintf "~a ~a" (caddr k) (cadr k))))
                    (and (not (equal? (list (shape-list m) (morph-dtype m)) (cdr k)))
                         (cons (make-problem (cdr p) 'donation arg-text out-text #f)
                               (sprintf "output ~a (~a) is donated to argument ~a (~a)"
                                        (car p) out-text (cdr p) arg-text)))))
                (ssa-function-donate f))))
      (when (pair? bad)
        (device-array-error
         'ssa-function-call (ssa-function-name f) 'donation (map car bad)
         (sprintf "~a: a donated output must have the shape and dtype of its argument: ~a."
                  (ssa-function-name f) (string-join (map cdr bad) "; "))))))

  (define (string-join strs sep)
    (if (null? strs) ""
        (fold-left (lambda (acc s) (string-append acc sep s)) (car strs) (cdr strs))))

  (define (fold-left f init xs)
    (if (null? xs) init (fold-left f (f init (car xs)) (cdr xs))))

  ;;; ================================================================
  ;;; Calling
  ;;; ================================================================

  (define (find-specialization! f key wrt-names bindings observed)
    ;; The specialization for KEY, WRT-NAMES and OBSERVED, moved to the
    ;; front, or a new one.
    (let* ((specs (ssa-function-specs f))
           (hit (find (lambda (s) (and (equal? (spec-key s) key)
                                       (equal? (spec-wrt-names s) wrt-names)
                                       (equal? (spec-observed s) observed)))
                      specs)))
      (if hit
          (begin (ssa-function-specs-set! f (cons hit (delete hit specs eq?))) hit)
          (let* ((_ (when (and (ssa-function-context f) (pair? specs))
                      (error 'ssa-function-call
                             "a function with its own context has one specialization; arguments differ"
                             (ssa-function-name f) key (spec-key (car specs)))))
                 (s (compile-specialization f key wrt-names bindings observed))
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

  ;;; ================================================================
  ;;; Where a call runs
  ;;; ================================================================

  ;; The device backend that runs calls on device dev, or #f.
  (define (backend-for dev)
    (let ((b (current-device-backend)))
      (and b (device-backend-residency? b) (eq? (device-backend-device b) dev) b)))

  (define (value-text v)
    (if (device-array? v)
        (sprintf "~a ~a on ~a" (device-array-dtype v) (device-array-shape v) (device-label (device-array-device v)))
        (sprintf "a host array ~a ~a" (morph-dtype v) (shape-list v))))

  ;; The device a call with BINDINGS runs on, and the problems that keep it
  ;; from running: (values device problems).  The device is that of the
  ;; device arrays bound, or the host device when none is.
  (define (call-device f bindings)
    (let* ((das (filter (lambda (b) (device-array? (cdr b))) bindings))
           (dead (filter-map
                  (lambda (b)
                    (let* ((da (cdr b)) (st (device-array-state da)))
                      (and (not (eq? st 'live))
                           (let ((kind (cond ((eq? st 'freed) 'freed)
                                             ((eq? (car st) 'consumed) 'consumed)
                                             (else 'failed-input))))
                             (make-problem (car b) kind "a live device array"
                                           (device-array-state-text da)
                                           (device-array-origin-text da))))))
                  das))
           (devices (delete-duplicates (map (lambda (b) (device-array-device (cdr b))) das) eq?))
           ;; With no device arrays, the call runs where the registered
           ;; backend that takes device arrays runs, or on the host.
           (dev (cond ((pair? devices) (car devices))
                      ((let ((b (current-device-backend)))
                         (and b (device-backend-residency? b) (device-backend-device b))))
                      (else (host-device)))))
      (cond
       ((> (length devices) 1)
        (values dev
                (append dead
                        (map (lambda (b)
                               (make-problem (car b) 'wrong-device "all arguments on one device"
                                             (device-label (device-array-device (cdr b)))
                                             (device-array-history-text (cdr b))))
                             das))))
       ((or (host-device? dev) (backend-for dev)) (values dev dead))
       (else
        (values dev
                (append dead
                        (map (lambda (b)
                               (make-problem (car b) 'no-backend
                                             (sprintf "no device backend registered for ~a runs this function, so it would run on the host; device-get makes a host array"
                                                      (device-label dev))
                                             (device-label dev) (device-array-history-text (cdr b))))
                             (filter (lambda (b) (device-array-live? (cdr b))) das))))))))

  (define (problems-message f problems)
    (let ((n (length (delete-duplicates (map problem-argument problems) eq?))))
      (if (eq? (problem-kind (car problems)) 'wrong-device)
          (sprintf "~a: the arguments are on several devices, but a call runs on one: ~a."
                   (ssa-function-name f)
                   (string-join (map (lambda (p) (sprintf "~a is on ~a (~a)" (problem-argument p)
                                                          (problem-found p) (problem-history p)))
                                     (filter (lambda (p) (eq? (problem-kind p) 'wrong-device)) problems))
                                "; "))
          (sprintf "~a: ~a cannot be used: ~a."
                   (ssa-function-name f)
                   (if (= n 1) "1 argument" (sprintf "~a arguments" n))
                   (string-join (map problem-text problems) "; ")))))

  (define (check-call f bindings)
    ;; The device the call runs on, after signalling every problem with
    ;; its bindings in one condition.
    (let-values (((dev problems) (call-device f bindings)))
      (when (pair? problems)
        (device-array-error 'ssa-function-call (ssa-function-name f) (problem-kind (car problems))
                            problems (problems-message f problems)))
      dev))

  ;;; ================================================================
  ;;; Donated outputs on the host device
  ;;; ================================================================

  ;; On the host device, the storage of a device array is a host array of
  ;; its own, and a call computes its outputs into the buffers of the
  ;; specialization's pool, which the next call writes again.  A kept
  ;; output is therefore copied out of its buffer.  A donated output need
  ;; not be: it takes over the buffer it was computed in, and the storage
  ;; of the device array donated to it, which the call consumes, takes the
  ;; buffer's place in the pool.  The replay looks its buffers up in the
  ;; pool at every call, so it then writes that storage instead.

  ;; The procedure (f message) that receives warnings about calls of the
  ;; compiled function f, message being a string in the caller's names;
  ;; by default it writes them to the current error port.
  (define ssa-function-warning-handler
    (make-parameter
     (lambda (f message)
       (let ((port (current-error-port)))
         (display "Warning: " port)
         (display message port)
         (newline port)))
     (lambda (h)
       (unless (procedure? h)
         (error 'ssa-function-warning-handler "the warning handler must be a procedure of two arguments" h))
       h)))

  ;; The number of elements of the typed vector v, or #f for another object.
  (define (typed-length v)
    (cond ((f32vector? v) (f32vector-length v))
          ((f64vector? v) (f64vector-length v))
          ((s32vector? v) (s32vector-length v))
          ((s64vector? v) (s64vector-length v))
          ((u32vector? v) (u32vector-length v))
          ((u64vector? v) (u64vector-length v))
          (else #f)))

  ;; The slot of pool whose buffer is the vector data, or #f.
  (define (buffer-slot pool data)
    (let ((buffers (buffer-pool-buffers pool)))
      (let loop ((i 0))
        (cond ((= i (vector-length buffers)) #f)
              ((eq? (vector-ref buffers i) data) i)
              (else (loop (+ i 1)))))))

  ;; A row-major array of shape and dtype over the typed vector data, which
  ;; may have more elements than the array: the storage of a device array
  ;; on the host device.
  (define (storage-over data shape dtype)
    (concrete-array data shape (compute-strides shape) 0 dtype -1 -1))

  ;; Whether donated output m, at position pos of the call's results, can
  ;; take over its buffer.  Returns three values: the pool slot of its
  ;; buffer, the data of the donated argument's storage and #f; or #f, the
  ;; reason it is copied instead, and for the reason size the number of
  ;; elements of its buffer.  The reasons:
  ;;   host-argument  the argument is bound to a host array, not a device array
  ;;   first-call     the call traced the program, so m is not in the pool yet
  ;;   not-in-pool    m is not a buffer of the pool (an argument or a
  ;;                  constant returned as it is, or a view of one)
  ;;   size           the buffer and the argument's storage differ in size;
  ;;                  a buffer may be larger than the array in it.  The
  ;;                  caller copies the output at the buffer's size when
  ;;                  the buffer has at most twice its elements, so that
  ;;                  the next call moves it, and otherwise at its own
  ;;                  size at every call (counted as larger-memory)
  ;;   shared         another output or gradient has m's values or the
  ;;                  argument's, or the argument's storage moved already
  ;;                  in this call
  ;; positions lists the result position of every output and gradient;
  ;; moved the storage data already moved in this call.
  (define (donation-move spec bindings argument pos m results positions first-call? moved)
    (let* ((b (assq argument bindings))
           (da (and b (cdr b)))
           (pool (morphism-context-pool (spec-ctx spec)))
           (data (and (concrete-row-major? m) (array-data m)))
           (slot (and data pool (buffer-slot pool data))))
      (cond
       ((not (and (device-array? da) (device-array-live? da))) (values #f 'host-argument #f))
       ((not slot) (values #f (if first-call? 'first-call 'not-in-pool) #f))
       (else
        (let* ((s (device-array-storage da))
               (s-data (array-data s))
               (n (vector-ref (buffer-pool-sizes pool) slot))
               (same? (lambda (v d) (and (array-morphism? v) (eq? (array-data v) d)))))
          (cond
           ((not (and (concrete-row-major? s)
                      (eq? (morph-dtype s) (morph-dtype m))
                      (eqv? (typed-length s-data) n)))
            (values #f 'size n))
           ((or (memq s-data moved)
                (> (length (filter (lambda (p) (= p pos)) positions)) 1)
                (let loop ((j 0))
                  (and (< j (vector-length results))
                       (or (and (not (= j pos))
                                (let ((v (vector-ref results j)))
                                  (or (same? v data) (same? v s-data))))
                           (loop (+ j 1))))))
            (values #f 'shared #f))
           (else (values slot s-data #f))))))))

  ;; Counts, in spec's donation stats, one donated output moved (reason #f)
  ;; or copied for reason.
  (define (count-donation! spec reason)
    (let ((d (spec-donation spec)))
      (if (not reason)
          (vector-set! d 0 (+ 1 (vector-ref d 0)))
          (let ((copied (vector-ref d 1)))
            (vector-set! d 1 (if (assq reason copied)
                                 (map (lambda (x) (if (eq? (car x) reason) (cons reason (+ 1 (cdr x))) x)) copied)
                                 (append copied (list (cons reason 1)))))))))

  ;; Records, in spec's donation stats, that the memory of donated output
  ;; output, just moved, holds bytes bytes beyond its elements.
  (define (note-spare-bytes! spec output bytes)
    (let* ((d (spec-donation spec)) (spare (vector-ref d 2)))
      (vector-set! d 2 (cons (cons output bytes)
                             (remove (lambda (e) (eq? (car e) output)) spare)))))

  ;; Warns, once per function and output, that donated output output of f,
  ;; of bytes bytes, is copied at each call for reason.  A copy for a
  ;; reason the caller chose (host-argument), on the first call, or for
  ;; the reason size, after which the next call moves the output, is only
  ;; counted.
  (define (warn-donation-copy! f output argument bytes reason)
    (when (and (memq reason '(not-in-pool shared))
               (not (memq output (ssa-function-donation-warned f))))
      (ssa-function-donation-warned-set! f (cons output (ssa-function-donation-warned f)))
      ((ssa-function-warning-handler)
       f
       (sprintf "~a: output ~a is donated to argument ~a, but on the host device each call copies it (~a bytes) instead of reusing the argument's memory, because ~a. ssa-function-stats counts these copies under donation."
                (ssa-function-name f) output argument bytes
                (case reason
                  ((not-in-pool) "the call does not compute it into memory of its own (it is an argument or a constant returned as it is, or a view of one)")
                  (else "another output or gradient of the call has the same values, or the argument's values are also an output"))))))

  ;;; ================================================================
  ;;; Calling
  ;;; ================================================================

  (define (placeholder spec name shape dtype)
    ;; A zero array for NAME, bound in place of a device array while the
    ;; host traces a call that runs on another device.
    (let ((k (cons 'placeholder name)))
      (or (hash-table-ref/default (spec-staging spec) k #f)
          (let ((z (stand-in-array shape dtype)))
            (hash-table-set! (spec-staging spec) k z)
            z))))

  (define (check-names who kind names known)
    (for-each (lambda (n)
                (unless (memq n known)
                  (error who (sprintf "~a ~a is not one of ~a" kind n known))))
              names))

  ;; Runs one call of F and returns three values: the outputs, the
  ;; gradients and the completion.  Each output is a host array, a device
  ;; array (KEEP, donated outputs, and every output when ASYNC? and not in
  ;; FETCH) or an array future (FETCH); each gradient a host array, or a
  ;; device array with KEEP-GRADIENTS or ASYNC?.  On the host device, a
  ;; donated output takes over the buffer it was computed in rather than
  ;; being copied, when it can (see donation-move).
  (define (run-call who f bindings cotangents copy? into keep keep-gradients fetch observe async?
                    #!optional (loop-ask #f))
    ;; LOOP-ASK, for a call that hands a loop to the device, is a vector
    ;; #(until limit on-limit estimate #f start): output names for until
    ;; and estimate (or #f), and the other fields of make-device-loop.  The
    ;; call stores the device loop it hands to the backend in slot 4.
    (let ((dev (check-call f bindings)))
      (check-names who "observed output" observe (ssa-function-observe f))
      (let* ((key (binding-key bindings))
             (wrt-names (filter (ssa-function-wrt f) (map car key)))
             (observed (filter (lambda (o) (memq o observe)) (ssa-function-observe f)))
             (spec (find-specialization! f key wrt-names bindings observed))
             (program (spec-program spec))
             (constants (ssa-program-constants program))
             (ctx (spec-ctx spec))
             (n (+ 1 (ssa-function-calls f)))
             (fname (ssa-function-name f))
             (on-host? (host-device? dev))
             (out-names (map car (spec-outputs spec)))
             (donated (map car (ssa-function-donate f)))
             (_ (begin (check-names who "output" keep out-names)
                       (check-names who "output" fetch out-names)))
             (kept? (lambda (o) (or (memq o keep) (memq o donated) (and async? (not (memq o fetch))))))
             (keep-grads? (or keep-gradients async?)))
        (ssa-function-calls-set! f n)
        ;; Bind the arguments: a host array, or the contents of a device
        ;; array on the host, or a placeholder for one on another device.
        (for-each (lambda (b)
                    (let ((cid (cdr (assq (car b) (spec-arg-cids spec)))) (v (cdr b)))
                      (when cid
                        (hash-table-set! constants cid
                                         (cond ((not (device-array? v)) (staged spec (car b) v))
                                               (on-host? (staged spec (car b) (device-array-storage v)))
                                               (else (placeholder spec (car b) (device-array-shape v)
                                                                  (device-array-dtype v))))))))
                  bindings)
        ;; Bind the cotangents.
        (for-each (lambda (s)
                    (let ((c (assq (car s) cotangents)))
                      (unless c
                        (error who "missing cotangent for output" (car s)))
                      (let* ((m (let ((v (cdr c)))
                                  (cond ((and (device-array? v) (host-device? (device-array-device v)))
                                         (device-array-storage v))
                                        ((device-array? v)
                                         (error who (sprintf "the cotangent for ~a must be a host array or a device array on the host" (car s))))
                                        (else v))))
                             (expected (hash-table-ref/default constants (cdr s) #f)))
                        (unless (and (concrete-array? m)
                                     (equal? (morph-shape m) (morph-shape expected))
                                     (eq? (morph-dtype m) (morph-dtype expected)))
                          (error who "cotangent shape or dtype differs from its output" (car s)))
                        (hash-table-set! constants (cdr s) (staged spec (car s) m)))))
                  (spec-seed-cids spec))
        (let* ((grad-positions (filter-map (lambda (g) (and (integer? (cdr g)) g)) (spec-grads spec)))
               (request
                (and (not on-host?)
                     (make-call-request
                      fname n
                      (filter-map (lambda (b)
                                    (let ((cid (cdr (assq (car b) (spec-arg-cids spec)))))
                                      (and cid (device-array? (cdr b)) (list cid (car b) (cdr b)))))
                                  bindings)
                      (filter-map (lambda (a) (and (cdr a) (cons (cdr a) (car a)))) (spec-arg-cids spec))
                      (append (filter-map (lambda (o) (and (kept? (car o))
                                                           (cons (cdr o) (list 'output fname (car o) n))))
                                          (spec-outputs spec))
                              (if keep-grads?
                                  (map (lambda (g) (cons (cdr g) (list 'gradient fname (car g) n))) grad-positions)
                                  '()))
                      (filter-map (lambda (o) (and (memq (car o) fetch) (not (kept? (car o))) (cdr o)))
                                  (spec-outputs spec))
                      (filter-map (lambda (p)
                                    (let ((cid (cdr (assq (cdr p) (spec-arg-cids spec))))
                                          (pos (cdr (assq (car p) (spec-outputs spec)))))
                                      (and cid (device-array? (cdr (assq (cdr p) bindings))) (cons pos cid))))
                                  (ssa-function-donate f))
                      (not async?)
                      (and loop-ask
                           (let* ((index (lambda (name) (and name (cdr (assq name (spec-outputs spec))))))
                                  (dl (make-device-loop (index (vector-ref loop-ask 0)) (vector-ref loop-ask 1)
                                                        (vector-ref loop-ask 2) (index (vector-ref loop-ask 3))
                                                        (vector-ref loop-ask 5))))
                             (vector-set! loop-ask 4 dl)
                             dl))
                      #f)))
               (device-args? (any (lambda (b) (and (device-array? (cdr b))
                                                   (not (host-device? (device-array-device (cdr b))))))
                                  bindings))
               ;; The call traces the program when its context is in trace mode.
               (first-call? (eq? (context-mode ctx) 'trace))
               (results (run-program! who f spec ctx program request device-args?))
               (completion (or (and request (call-request-completion request))
                               (completed-completion (sprintf "~a call ~a on ~a" fname n (device-label dev)) dev)))
               ;; A host array the caller receives: in place, a copy, or
               ;; copied into a vector of INTO.
               (host-result (lambda (m) (if copy? (copy-concrete-array m) m)))
               ;; A host array that is kept goes to the call's device.
               (as-kept (lambda (m origin)
                          (if (device-array? m)
                              m
                              (make-device-array dev (device-storage-upload dev m)
                                                 (shape-list m) (morph-dtype m) origin))))
               (as-fetched (lambda (m)
                             (if (array-future? m)
                                 m
                                 (let ((c (copy-concrete-array m)))
                                   (make-array-future (host-device) (lambda () #t) (lambda () c)
                                                      "an output copied to the host")))))
               ;; On the host device, a donated output takes over its
               ;; buffer when it can (see donation-move); otherwise it is
               ;; kept as a copy, and the reason counted.
               (positions (append (map cdr (spec-outputs spec))
                                  (filter integer? (map cdr (spec-grads spec)))))
               (moved '())
               (kept-donated
                (lambda (name pos m origin)
                  (if (device-array? m)
                      m
                      (let ((argument (cdr (assq name (ssa-function-donate f)))))
                        (let-values (((slot x size) (donation-move spec bindings argument pos m results
                                                                   positions first-call? moved)))
                          (cond
                           (slot
                            (vector-set! (buffer-pool-buffers (morphism-context-pool ctx)) slot x)
                            (set! moved (cons x moved))
                            (count-donation! spec #f)
                            (note-spare-bytes! spec name
                                               (* (- (vector-ref (buffer-pool-sizes (morphism-context-pool ctx)) slot)
                                                     (shape-size (morph-shape m)))
                                                  (dtype-size (morph-dtype m))))
                            (make-device-array dev (storage-over (array-data m) (morph-shape m) (morph-dtype m))
                                               (shape-list m) (morph-dtype m) origin))
                           ((and (eq? x 'size) (<= size (* 2 (shape-size (morph-shape m)))))
                            ;; The copy gets as many elements as the
                            ;; buffer, so that the next call that
                            ;; donates it can move its output.
                            (count-donation! spec 'size)
                            (let ((v (allocate-typed-vector (morph-dtype m) size)))
                              (copy-concrete-array-into m v)
                              (make-device-array dev (storage-over v (morph-shape m) (morph-dtype m))
                                                 (shape-list m) (morph-dtype m) origin)))
                           (else
                            ;; An output in a buffer more than twice its
                            ;; size is copied at its own size, so that
                            ;; it does not hold that buffer.
                            (count-donation! spec (if (eq? x 'size) 'larger-memory x))
                            (warn-donation-copy! f name argument
                                                 (* (shape-size (morph-shape m)) (dtype-size (morph-dtype m)))
                                                 x)
                            (as-kept m origin))))))))
               ;; An output that is an argument bound to a device array on
               ;; another device comes back as its placeholder: it is a copy
               ;; of that device array.
               (bound-output (lambda (m)
                               (and (not on-host?)
                                    (let ((b (find (lambda (b)
                                                     (and (device-array? (cdr b))
                                                          (eq? m (hash-table-ref/default
                                                                  (spec-staging spec) (cons 'placeholder (car b)) #f))))
                                                   bindings)))
                                      (and b (device-copy (cdr b)))))))
               (outputs
                (map (lambda (o)
                       (let* ((m0 (vector-ref results (cdr o)))
                              ;; A device array the backend returned is
                              ;; not a placeholder.
                              (m (if (device-array? m0) m0 (or (bound-output m0) m0)))
                              (name (car o)))
                         (cons name
                               (cond ((and on-host? (memq name donated))
                                      (kept-donated name (cdr o) m (list 'output fname name n)))
                                     ((kept? name) (as-kept m (list 'output fname name n)))
                                     ((device-array? m)
                                      (if (memq name fetch) (device-get-async m) (device-get m)))
                                     ((memq name fetch) (as-fetched m))
                                     ((assq name into) => (lambda (d) (copy-concrete-array-into m (cdr d))))
                                     (else (host-result m))))))
                     (spec-outputs spec)))
               (gradients
                (map (lambda (g)
                       (let ((m (if (integer? (cdr g)) (vector-ref results (cdr g)) (cdr g))))
                         (cons (car g)
                               (if keep-grads?
                                   (as-kept m (list 'gradient fname (car g) n))
                                   (if (integer? (cdr g)) (host-result m) m)))))
                     (spec-grads spec))))
          ;; The device arrays bound to donated arguments now belong to the
          ;; call.  The program does not read an argument that has no
          ;; constant, so the backend never received its device array: its
          ;; storage is released, and a backend can give the memory to the
          ;; output it was donated to in the next call.
          (for-each (lambda (p)
                      (let ((b (assq (cdr p) bindings)))
                        (when (and b (device-array? (cdr b)) (device-array-live? (cdr b)))
                          (device-array-consume! (cdr b) fname n (cdr p)
                                                 (and request (not (cdr (assq (cdr p) (spec-arg-cids spec)))))))))
                    (ssa-function-donate f))
          (values outputs gradients completion)))))

  ;; After a call that failed with exn once its work may have been queued,
  ;; the device arrays donated to it that are still live may be partly
  ;; overwritten: they are marked failed.  A location error is raised
  ;; before anything is queued and leaves them as they are.
  (define (fail-donated! request exn)
    (unless (device-array-error? exn)
      (let ((message (if (and (condition? exn) ((condition-predicate 'exn) exn))
                         ((condition-property-accessor 'exn 'message) exn)
                         "an error")))
        (for-each (lambda (d)
                    (let ((b (find (lambda (b) (eq? (car b) (cdr d))) (call-request-bindings request))))
                      (when (and b (device-array-live? (caddr b)))
                        (device-array-fail! (caddr b) (call-request-function request)
                                            (call-request-call request) message))))
                  (call-request-donations request)))))

  (define (run-program! who f spec ctx program request device-args?)
    ;; Runs PROGRAM in CTX and returns the vector of its outputs.  With a
    ;; call request, the call runs on the request's device.  When device
    ;; arrays of that device are bound (DEVICE-ARGS?), a first call traces on
    ;; the host with placeholders and then runs as the first replay, so that
    ;; the device sees the real call.  A first call whose trace is dry (see
    ;; dry-trace) also runs as the first replay, its trace giving no values.
    (let* ((dry? (and (eq? (context-mode ctx) 'trace)
                      (case (dry-trace)
                        ((always) #t)
                        ((#t) device-args?)
                        (else #f))))
           (once (lambda ()
                  (let* ((mode (context-mode ctx))
                         (t0 (now-ms))
                         (results (list->vector
                                   (if (and request (eq? mode 'replay))
                                       (handle-exceptions exn
                                         (begin (fail-donated! request exn) (abort exn))
                                         (parameterize ((current-call-request request))
                                           (ssa-realize/ctx ctx program)))
                                       (ssa-realize/ctx ctx program))))
                         (dt (- (now-ms) t0)))
                    (unless (eq? mode 'replay) (finalize-context! ctx))
                    (reset-context! ctx)
                    (cond ((not (spec-trace-ms spec)) (spec-trace-ms-set! spec dt))
                          ((not (spec-first-replay-ms spec)) (spec-first-replay-ms-set! spec dt)))
                    (values results mode)))))
      (when (eq? (context-mode ctx) 'trace)
        (context-dry-set! ctx dry?)
        (spec-trace-set! spec (if dry? 'dry 'computing)))
      (let-values (((results mode) (once)))
        (let-values (((results mode) (if (and (or device-args? dry?) (not (eq? mode 'replay)))
                                         (once)
                                         (values results mode))))
          (when device-args?
            (let ((dp (ssa-program-device-plan program)))
              (unless (and dp (device-backend-residency? (car dp)))
                (device-array-error
                 who (ssa-function-name f) 'no-backend '()
                 (sprintf "~a: the device backend for ~a did not take this function's plan, so the call cannot run on that device; device-get makes host arrays, which run on the host."
                          (ssa-function-name f) (device-label (device-backend-device (current-device-backend))))))))
          (spec-calls-set! spec (+ 1 (spec-calls spec)))
          results))))

  (define (ssa-function-call f bindings #!key (cotangents '()) (copy? #f) (into '())
                             (keep '()) (keep-gradients #f) (fetch '()) (observe '()))
    "Runs F on BINDINGS, an association list from argument names to arrays
     or device arrays, and returns two values: an association list from
     output names to their values, and one from the names of the
     differentiated arguments to their gradients.  The call waits for its
     work.

     An output is a host array unless it is named in KEEP or donated, when
     it is a device array on the call's device, or named in FETCH, when it
     is an array future (see device-array.scm).  With KEEP-GRADIENTS true
     the gradients are device arrays too.  OBSERVE names observed outputs
     to compute.  COTANGENTS gives an array for every output named in the
     function's cotangents.  Host arrays returned are overwritten by the
     next call of the same specialization unless COPY? is true.  INTO is
     an association list from output names to typed vectors: those outputs
     are copied, in row-major order, into the given vectors, and are
     returned as arrays over them."
    (let-values (((outputs gradients completion)
                  (run-call 'ssa-function-call f bindings cotangents copy? into keep keep-gradients fetch
                            observe #f)))
      (block-until-ready! completion)
      (values outputs gradients)))

  (define (ssa-function-call/async f bindings #!key (cotangents '()) (fetch '()) (observe '()))
    "Runs F on BINDINGS as ssa-function-call does, without waiting for its
     work, and returns three values: the outputs, each a device array on
     the call's device or, when named in FETCH, an array future; the
     gradients, as device arrays; and the completion of the call (see
     block-until-ready!)."
    (run-call 'ssa-function-call/async f bindings cotangents #f '() '() #t fetch observe #t))

  ;;; ================================================================
  ;;; Loops
  ;;; ================================================================

  (define (frozen-function f until-arg)
    ;; The variant of F in which every donated output is
    ;; where(until, argument, output), with until the value of the argument
    ;; UNTIL-ARG: once the stop condition holds, iterations leave the state
    ;; as it is.
    (check-no-update f)
    (or (let ((e (assq until-arg (ssa-function-loop-fns f)))) (and e (cdr e)))
        (let* ((build (ssa-function-build f))
               (donate (ssa-function-donate f))
               (g (make-ssa-function
                   (lambda (args)
                     (let ((outs (build args))
                           (stop (var-value (cdr (assq until-arg args)))))
                       (map (lambda (o)
                              (let ((p (assq (car o) donate)))
                                (if p
                                    (cons (car o) (var-where stop (cdr (assq (cdr p) args)) (as-variable (cdr o))))
                                    o)))
                            outs)))
                   name: (ssa-function-name f) donate: donate
                   max-specializations: (ssa-function-max-specializations f))))
          (ssa-function-loop-fns-set! f (cons (cons until-arg g) (ssa-function-loop-fns f)))
          g)))

  (define (check-no-update f)
    (when (ssa-function-update f)
      (error 'ssa-function-loop
             (sprintf "~a: a loop with until: runs a variant of the function without its update; loop with steps: instead, or call the function in a loop of your own"
                      (ssa-function-name f)))))

  (define (held-name o)
    ;; The hidden argument that holds output O in a held loop variant.
    (string->symbol (string-append (symbol->string o) "/held")))

  (define (held-function f until-arg extras)
    ;; The variant of F that a loop runs on a device after its first
    ;; iteration: as the frozen variant, and in addition each output in
    ;; EXTRAS, which F does not donate, is where(until, held, output), with
    ;; held a hidden argument to which the output is donated.  Once the stop
    ;; condition holds, every output of an iteration equals the last
    ;; counted iteration's.
    (check-no-update f)
    (let ((key (list 'held until-arg extras)))
      (or (let ((e (assoc key (ssa-function-loop-fns f)))) (and e (cdr e)))
          (let* ((build (ssa-function-build f))
                 (donate (ssa-function-donate f))
                 (g (make-ssa-function
                     (lambda (args)
                       (let ((outs (build args))
                             (stop (var-value (cdr (assq until-arg args)))))
                         (map (lambda (o)
                                (let* ((p (assq (car o) donate))
                                       (prev (if p
                                                 (cdr (assq (cdr p) args))
                                                 (let ((h (assq (held-name (car o)) args))) (and h (cdr h))))))
                                  (if prev
                                      (cons (car o) (var-where stop prev (as-variable (cdr o))))
                                      o)))
                              outs)))
                     name: (ssa-function-name f)
                     donate: (append donate (map (lambda (o) (cons o (held-name o))) extras))
                     max-specializations: (ssa-function-max-specializations f))))
            (ssa-function-loop-fns-set! f (cons (cons key g) (ssa-function-loop-fns f)))
            g))))

  (define (ssa-function-loop-function f until #!optional (device? #f))
    "The function that ssa-function-loop runs for F: with UNTIL, the name of
     an output donated to an argument, the variant of F that keeps the
     state once UNTIL's argument is not zero; with UNTIL #f, F itself.
     With DEVICE? true and UNTIL, the variant that a loop on a device runs
     after its first iteration, which also keeps the outputs F does not
     donate (the one made last, or #f before any such loop).  Its
     specializations (see ssa-function-specialization) hold the plans the
     loop's calls run."
    (if until
        (let ((p (assq until (ssa-function-donate f))))
          (unless p
            (device-array-error 'ssa-function-loop-function (ssa-function-name f) 'loop '()
                                (sprintf "~a: the until: output ~a is not donated to an argument"
                                         (ssa-function-name f) until)))
          (if device?
              (let ((e (find (lambda (e) (and (pair? (car e)) (eq? (caar e) 'held) (eq? (cadar e) (cdr p))))
                             (ssa-function-loop-fns f))))
                (and e (cdr e)))
              (frozen-function f (cdr p))))
        f))

  (define (stop-flag? arr)
    ;; True when the first element of the host array ARR is not zero.
    (cases array-morphism arr
      (concrete-array (data shape strides offset dtype alloc-id batch-axis)
        (not (zero? (typed-vector-ref data dtype offset))))
      (else #f)))

  (define (ssa-function-loop f bindings #!key (until #f) (steps #f) (max-steps #f) (on-limit 'error)
                             (keep '()) (fetch '()) (estimate #f))
    "Calls F again and again, starting from BINDINGS, and returns two
     values: the outputs of the last iteration and a completion.  After
     each iteration, every donated output (see make-ssa-function) becomes
     the argument it is donated to; the other arguments stay bound.

     With UNTIL, the name of an output that must be donated to an argument
     (for example (done . done)), the loop stops after the first iteration
     whose UNTIL output has a first element that is not zero.  It runs a
     variant of F in which each donated output keeps its argument's value
     where UNTIL's argument is not zero, so that iterations after the stop
     change nothing.  MAX-STEPS bounds such a loop: reaching it signals a
     device-array condition of kind loop-limit, or with ON-LIMIT 'stop ends
     the loop normally.  With STEPS and no UNTIL, the loop runs exactly
     STEPS iterations.

     On a device whose backend runs loops, the whole loop after its first
     iteration runs there without waiting, and its errors, loop-limit
     included, are signalled when its completion is waited on.  Such a loop
     may run iterations after the stop; the variant it runs keeps every
     output, donated or not, as the last counted iteration left it, so the
     outputs equal those of a loop on the host.  ESTIMATE names a
     one-element output that estimates how many iterations are still to
     run; such a backend uses it to choose how many iterations to queue at
     a time.

     The donated outputs and the outputs in KEEP are device arrays; those
     in FETCH array futures; the others host arrays.  The outputs also hold
     loop-iterations, a device array of one s64 element: the number of
     iterations run.  The first iteration always counts, and each later
     one counts when it starts with UNTIL's argument zero."
    (let* ((fname (ssa-function-name f))
           (donate (ssa-function-donate f))
           (fail (lambda (message)
                   (device-array-error 'ssa-function-loop fname 'loop '() (sprintf "~a: ~a" fname message)))))
      (when (null? donate)
        (fail "a loop needs donated outputs (donate: in make-ssa-function), which carry its state from one iteration to the next"))
      (unless (or until steps)
        (fail "a loop needs until: (an output that says when to stop) or steps: (a number of iterations)"))
      (when (and until (not (assq until donate)))
        (fail (sprintf "the until: output ~a must be donated to an argument, for example (~a . ~a), so that the loop's state includes it"
                       until until until)))
      (when (and steps (not (and (exact-integer? steps) (>= steps 0))))
        (fail (sprintf "steps: must be a non-negative integer, not ~s" steps)))
      (when (and max-steps (not (and (exact-integer? max-steps) (>= max-steps 0))))
        (fail (sprintf "max-steps: must be a non-negative integer, not ~s" max-steps)))
      (unless (memq on-limit '(error stop))
        (fail (sprintf "on-limit: must be error or stop, not ~s" on-limit)))
      (when (and estimate (not (symbol? estimate)))
        (fail (sprintf "estimate: must name an output, not ~s" estimate)))
      (let* ((g (if until (frozen-function f (cdr (assq until donate))) f))
             (limit (or (and until max-steps) steps))
             (limit-error
              (lambda ()
                (device-array-error
                 'ssa-function-loop fname 'loop-limit '()
                 (sprintf "~a: the loop did not stop within ~a iterations: its until: output ~a stayed 0. Pass on-limit: 'stop to end such a loop without an error."
                          fname limit until))))
             ;; The bindings of the next iteration of FN, after one whose
             ;; outputs are OUTPUTS.
             (next-bindings
              (lambda (fn bindings outputs)
                (let ((d (ssa-function-donate fn)))
                  (map (lambda (b)
                         (let ((p (find (lambda (p) (eq? (cdr p) (car b))) d)))
                           (if p (cons (car b) (cdr (assq (car p) outputs))) b)))
                       bindings))))
             (stopped? (lambda (outputs) (and until (stop-flag? (device-get (cdr (assq until outputs))))))))
        ;; One call of FN per iteration, from iteration I + 1, after an
        ;; iteration whose outputs are LAST (or none, when I is 0).
        (define (per-call fn bindings i last)
          (cond
           ((and limit (= i limit) (or (not until) (eq? on-limit 'stop) (= i 0)))
            (finish-loop f last bindings i keep fetch))
           ((and limit (= i limit)) (limit-error))
           (else
            (let-values (((outputs gradients completion)
                          (run-call 'ssa-function-loop fn bindings '() #f '()
                                    (append (map car (ssa-function-donate fn)) keep fetch) #f '() '() #f)))
              (after fn outputs bindings (+ i 1))))))
        ;; Goes on after iteration I of FN, whose outputs are OUTPUTS.
        (define (after fn outputs bindings i)
          (let ((next (next-bindings fn bindings outputs)))
            (if (stopped? outputs)
                (finish-loop f outputs next i keep fetch)
                (per-call fn next i outputs))))
        ;; Hands FN's loop to the backend, after START iterations: the
        ;; backend runs it to its end, or runs one iteration and the loop
        ;; goes on one call each.
        (define (on-device fn bindings start)
          (let ((ask (vector until limit on-limit estimate #f start)))
            (let-values (((outputs gradients completion)
                          (run-call 'ssa-function-loop fn bindings '() #f '()
                                    (append (map car (ssa-function-donate fn)) keep) #f fetch '() #t ask)))
              (let ((dl (vector-ref ask 4)))
                (if (and dl (device-loop-form dl))
                    (finish-device-loop f outputs dl completion keep fetch)
                    (after fn outputs bindings (+ start 1)))))))
        (let-values (((dev problems) (call-device f bindings)))
          (if (or (host-device? dev) (pair? problems) (and limit (= limit 0)))
              (per-call g bindings 0 #f)
              ;; The loop's state lives on the device: a donated argument
              ;; bound to a host array is put there first.
              (let ((bindings (map (lambda (b)
                                     (if (and (find (lambda (p) (eq? (cdr p) (car b))) donate)
                                              (not (device-array? (cdr b))))
                                         (cons (car b) (device-put (cdr b) dev))
                                         b))
                                   bindings)))
                (if (not until)
                    (on-device g bindings 0)
                    ;; The first iteration runs as a call of its own, whose
                    ;; outputs seed the hidden arguments of the variant
                    ;; that runs the rest of the loop on the device.
                    (let-values (((outputs gradients completion)
                                  (run-call 'ssa-function-loop g bindings '() #f '() '() #f '() '() #t)))
                      (let ((next (next-bindings g bindings outputs)))
                        (if (or (stopped? outputs) (and limit (= limit 1)))
                            (finish-loop f outputs next 1 keep fetch)
                            (let* ((extras (filter (lambda (n) (not (assq n donate))) (map car outputs)))
                                   (h (held-function f (cdr (assq until donate)) extras)))
                              (on-device h
                                         (append next
                                                 (map (lambda (o) (cons (held-name o) (cdr (assq o outputs))))
                                                      extras))
                                         1))))))))))))

  (define (finish-device-loop f outputs dl completion keep fetch)
    ;; The outputs of a loop that the backend ran to its end, and its
    ;; completion: donated and kept outputs as device arrays, fetched ones
    ;; as futures, the others copied to the host.
    (let* ((fname (ssa-function-name f))
           (donated (map car (ssa-function-donate f)))
           (outs (map (lambda (o)
                        (let ((v (cdr o)) (name (car o)))
                          (when (device-array? v)
                            (device-array-origin-set! v (list 'loop-output fname name #f)))
                          (cons name
                                (cond ((not (device-array? v)) v)
                                      ((memq name fetch) (device-get-async v))
                                      ((or (memq name donated) (memq name keep)) v)
                                      (else (device-get v))))))
                      outputs)))
      (values (append outs (list (cons 'loop-iterations (device-loop-iterations dl))))
              completion)))

  (define (finish-loop f outputs bindings iterations keep fetch)
    ;; The outputs of a loop that ran ITERATIONS iterations, and its
    ;; completion: donated and kept outputs as device arrays, fetched ones
    ;; as futures, the others as host arrays.
    (let* ((fname (ssa-function-name f))
           (donated (map car (ssa-function-donate f)))
           (dev (let ((d (find device-array? (map cdr (or outputs bindings)))))
                  (if d (device-array-device d) (host-device))))
           (count (device-put (make-morphism (s64vector iterations) '(1) 's64) dev))
           (outs (map (lambda (o)
                        (let ((v (cdr o)) (name (car o)))
                          (when (device-array? v)
                            (device-array-origin-set! v (list 'loop-output fname name iterations)))
                          (cons name
                                (cond ((not (device-array? v)) v)
                                      ((memq name fetch) (device-get-async v))
                                      ((or (memq name donated) (memq name keep)) v)
                                      (else (device-get v))))))
                      (or outputs '()))))
      (values (append outs (list (cons 'loop-iterations count)))
              (completed-completion (sprintf "a loop of ~a, ~a iterations, on ~a" fname iterations (device-label dev))
                                    dev))))

  (define (ssa-function-check-bindings f bindings)
    "What a call of F with BINDINGS would do with each argument, without
     running it: for each argument, in order, an association list of
     (argument . name), (value . host-array or device-array), (device . the
     name of the value's device, or host for a host array), (history . the
     device array's history, or #f), and (action . a): bound (used where
     it is), uploaded (a host array copied to the call's device), consumed
     (a device array donated to the call) or rejected, with (reason . text)
     for a rejected argument."
    (let-values (((dev problems) (call-device f bindings)))
      (map (lambda (b)
             (let* ((name (car b)) (v (cdr b))
                    (p (find (lambda (p) (eq? (problem-argument p) name)) problems))
                    (da? (device-array? v)))
               `((argument . ,name)
                 (value . ,(if da? 'device-array 'host-array))
                 (device . ,(if da? (device-label (device-array-device v)) "host"))
                 (history . ,(and da? (device-array-history-text v)))
                 (action . ,(cond (p 'rejected)
                                  ((and (not da?) (not (host-device? dev))) 'uploaded)
                                  ((and da? (memq name (map cdr (ssa-function-donate f)))) 'consumed)
                                  (else 'bound)))
                 ,@(if p `((reason . ,(problem-text p))) '()))))
           bindings)))

  ;;; ================================================================
  ;;; Inspection
  ;;; ================================================================

  (define (ssa-function-prepare! f bindings #!key (observe '()))
    "Compiles the specialization of F that a call with BINDINGS would use,
     if F has none yet, and traces it without running the call, so that
     the next call with these argument names, shapes and dtypes replays.
     The trace runs on placeholders and is dry unless dry-trace is #f.
     Use it to compile the specializations a run will need before timing
     it, or to measure the cost of a trace.  OBSERVE is as for
     ssa-function-call.  Returns the specialization's statistics, as one
     entry of ssa-function-stats."
    (check-call f bindings)
    (check-names 'ssa-function-prepare! "observed output" observe (ssa-function-observe f))
    (let* ((key (binding-key bindings))
           (wrt-names (filter (ssa-function-wrt f) (map car key)))
           (observed (filter (lambda (o) (memq o observe)) (ssa-function-observe f)))
           (spec (find-specialization! f key wrt-names bindings observed))
           (ctx (spec-ctx spec)))
      (when (eq? (context-mode ctx) 'trace)
        (let ((program (spec-program spec))
              (dry? (and (dry-trace) #t))
              (t0 (now-ms)))
          (for-each (lambda (k)
                      (let ((cid (cdr (assq (car k) (spec-arg-cids spec)))))
                        (when cid
                          (hash-table-set! (ssa-program-constants program) cid
                                           (placeholder spec (car k) (cadr k) (caddr k))))))
                    key)
          (context-dry-set! ctx dry?)
          (spec-trace-set! spec (if dry? 'dry 'computing))
          (ssa-realize/ctx ctx program)
          (finalize-context! ctx)
          (reset-context! ctx)
          (spec-trace-ms-set! spec (- (now-ms) t0))))
      (spec-stats spec)))

  (define (ssa-function-memory f bindings #!key (observe '()))
    "The memory the buffer pool of the specialization of F that a call
     with BINDINGS would use needs, prepared as by ssa-function-prepare!
     if it is not yet.  The trace is dry, so it takes seconds and commits
     no memory however large the pool.  The pool holds the values the
     program computes; the arguments' own arrays are not counted.  A
     device plan allocates at most these buffers.  Use it to check that a
     call fits a device before long work.  Returns an association list:
     (bytes . b), the pool's size in bytes; (buffers . n), its buffer
     count; (largest . l), the size in bytes of its largest buffer."
    (parameterize ((dry-trace (or (dry-trace) #t)))
      (ssa-function-prepare! f bindings observe: observe))
    (let* ((d (ssa-function-specialization f bindings))
           (pool (morphism-context-pool (cdr (assq 'context d))))
           (sizes (vector->list (buffer-pool-sizes pool)))
           (dtypes (vector->list (buffer-pool-dtypes pool)))
           (bytes (map (lambda (n dt) (* n (dtype-size dt))) sizes dtypes)))
      `((bytes . ,(apply + bytes))
        (buffers . ,(length bytes))
        (largest . ,(if (null? bytes) 0 (apply max bytes))))))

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
       (scalar-output . name), the output seeded with 1, or #f;
       (context . ctx), the specialization's morphism context;
       (trace . t), dry, computing or #f, as in ssa-function-stats."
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
             (scalar-output . ,(and (pair? wrt-names) (ssa-function-scalar-output f)))
             (context . ,(spec-ctx s))
             (trace . ,(spec-trace s))))))

  (define (ssa-function-stats f)
    "One association list per specialization of F, most recently used
     first: key, calls, build-ms (building and compiling the program),
     trace-ms (the first call), first-replay-ms (the second call, which
     compiles the replay plan), plan (replay-plan-stats, once the plan
     exists), wrt (the arguments differentiated) and unused (the
     arguments the program does not read), memory (the context-stats
     of the specialization's morphism context, once it has been called
     twice: bytes, the size of its buffer pool, and allocated-bytes, the
     memory its first call allocated, one buffer per value), and trace:
     dry when the first call's trace computed nothing (see dry-trace),
     computing when it did, #f before the first call.  donation counts
     the donated outputs of calls on the host device: moved, those that
     took over the memory the call computed them in, and copied, an
     alist from reasons to the number copied instead.  The reasons are
     host-argument (a host array was bound to the argument), first-call
     (the call traced the program), not-in-pool (the output is not
     computed into memory of its own: an argument or a constant returned
     as it is), size (the argument's memory differs in size from the
     memory the call computed the output in; the copy gets that size, so
     the next call moves it), larger-memory (that memory has more than
     twice the output's elements, and moving the output would hold it, so
     each call copies the output at its own size) and shared (another
     output or gradient has the same values).  not-in-pool and shared warn once per output
     through ssa-function-warning-handler.  spare-bytes is the memory
     the moved outputs hold beyond their elements, since memory a call
     computes into may be larger than the value in it, and
     spare-by-output the same for each output that holds any."
    (map spec-stats (ssa-function-specs f)))

  (define (spec-stats s)
    (let ()
           `((key . ,(spec-key s))
             (wrt . ,(spec-wrt-names s))
             (unused . ,(filter-map (lambda (a) (and (not (cdr a)) (car a))) (spec-arg-cids s)))
             (calls . ,(spec-calls s))
             (build-ms . ,(spec-build-ms s))
             (trace-ms . ,(spec-trace-ms s))
             (first-replay-ms . ,(spec-first-replay-ms s))
             (trace . ,(spec-trace s))
             (plan . ,(and (ssa-program-replay-plan (spec-program s))
                           (replay-plan-stats (spec-program s))))
             (memory . ,(context-stats (spec-ctx s)))
             (donation (moved . ,(vector-ref (spec-donation s) 0))
                       (copied . ,(vector-ref (spec-donation s) 1))
                       (spare-bytes . ,(apply + (map cdr (vector-ref (spec-donation s) 2))))
                       (spare-by-output . ,(filter (lambda (e) (> (cdr e) 0))
                                                   (reverse (vector-ref (spec-donation s) 2))))))))

  ;; A structural description of x: procedures become proc, numeric
  ;; vectors of more than 256 elements their dtype and length, records
  ;; their type and fields, and generated names (symbols that end in two
  ;; digits, other than dtypes) and the negative allocation ids of arrays
  ;; made outside a context their order of first appearance.
  (define (structure-description x)
    (let ((names (make-hash-table equal?)) (n 0) (path (make-hash-table eq?)))
      (define (name s)
        (or (hash-table-ref/default names s #f)
            (begin (set! n (+ n 1))
                   (hash-table-set! names s (list 'name n))
                   (list 'name n))))
      (define (generated? s)
        (let* ((str (symbol->string s)) (k (string-length str)))
          (and (> k 3)
               (not (memq s '(f32 f64 s32 s64 u32 u64)))
               (char-numeric? (string-ref str (- k 1)))
               (char-numeric? (string-ref str (- k 2))))))
      (define (numvec tag len ref x)
        (if (> len 256)
            (list 'numvec tag len)
            (cons 'numvec (cons tag (map (lambda (i) (ref x i)) (iota len))))))
      (define (walk x depth)
        (cond ((> depth 80) 'deep)
              ((procedure? x) 'proc)
              ((symbol? x) (if (generated? x) (name x) x))
              ((or (number? x) (string? x) (boolean? x) (null? x) (char? x)) x)
              ((pair? x) (cons (walk (car x) (+ depth 1)) (walk (cdr x) depth)))
              ((vector? x) (cons 'vector (map (lambda (e) (walk e (+ depth 1))) (vector->list x))))
              ((f32vector? x) (numvec 'f32 (f32vector-length x) f32vector-ref x))
              ((f64vector? x) (numvec 'f64 (f64vector-length x) f64vector-ref x))
              ((s32vector? x) (numvec 's32 (s32vector-length x) s32vector-ref x))
              ((s64vector? x) (numvec 's64 (s64vector-length x) s64vector-ref x))
              ((u32vector? x) (numvec 'u32 (u32vector-length x) u32vector-ref x))
              ((u64vector? x) (numvec 'u64 (u64vector-length x) u64vector-ref x))
              ((and (array-morphism? x) (concrete-array? x))
               (cases array-morphism x
                 (concrete-array (data shape strides offset dtype alloc-id batch-axis)
                   (list 'concrete-array (walk data (+ depth 1)) shape strides offset dtype
                         (if (< alloc-id 0) (name (list 'alloc-id alloc-id)) alloc-id)
                         batch-axis))
                 (else 'other)))
              ((##sys#generic-structure? x)
               (if (hash-table-ref/default path x #f)
                   'cycle
                   (begin
                     (hash-table-set! path x #t)
                     (let ((d (cons (##sys#slot x 0)
                                    (map (lambda (i) (walk (##sys#slot x i) (+ depth 1)))
                                         (iota (- (##sys#size x) 1) 1)))))
                       (hash-table-set! path x #f)
                       d))))
              (else 'other)))
      (walk x 0)))

  (define (ssa-function-plan-summary f #!optional bindings)
    "A description of the replay plan of the specialization of F that a
     call with BINDINGS uses (by default, the most recently used one), or
     #f when it has no plan yet.  Two
     specializations have equal descriptions when their replay plans,
     output specifications and buffer pools are the same: the
     instructions with their buffers, shapes, strides, dtypes and segops,
     and the dtype and size of each buffer and the buffer of each
     allocation.  The description is an association list with the
     entries plan, outputs, buffer-dtypes, buffer-sizes, assignment and
     memory (the context-stats of the specialization's context).  For
     tests and diagnostics: it compares the plans of a dry and a
     computing trace (see dry-trace)."
    (let* ((s (if bindings
                  (let ((d (ssa-function-specialization f bindings)))
                    (and d (cons (cdr (assq 'program d)) (cdr (assq 'context d)))))
                  (let ((specs (ssa-function-specs f)))
                    (and (pair? specs) (cons (spec-program (car specs)) (spec-ctx (car specs)))))))
           (prog (and s (car s)))
           (ctx (and s (cdr s))))
      (and prog
           (ssa-program-replay-plan prog)
           (let ((pool (morphism-context-pool ctx)))
             `((plan . ,(structure-description (ssa-program-replay-plan prog)))
               (outputs . ,(structure-description (ssa-program-output-specs prog)))
               (buffer-dtypes . ,(vector->list (buffer-pool-dtypes pool)))
               (buffer-sizes . ,(vector->list (buffer-pool-sizes pool)))
               (assignment . ,(vector->list (buffer-pool-assignment pool)))
               (memory . ,(context-stats ctx)))))))

  (define (ssa-function-forget! f)
    "Drops all specializations of F; the next call compiles again.  A
     function made with its own context cannot compile again, since the
     context keeps the buffer plan of its first program."
    (ssa-function-specs-set! f '()))

  ) ;; end module
