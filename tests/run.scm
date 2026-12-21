;;; tests/run.scm
;;; Run all test-*.scm suites in a single process and report a summary.
;;; Usage: csi -s tests/run.scm   (from the project root)
;;;        csi -s run.scm         (from within tests/)

(import scheme (scheme base) (chicken base) test)

;;; Override test-exit so included files do not terminate the process early.
;;; test-failure-count is a global parameter in the test egg that accumulates
;;; across all included files; we read it once at the end.
(define test-exit (lambda () (values)))

(include-relative "test-core.scm")
(include-relative "test-index-fn.scm")
(include-relative "test-scalar-ops.scm")
(include-relative "test-segop.scm")
(include-relative "test-basic-ops.scm")
(include-relative "test-batch-ops.scm")
(include-relative "test-batch-matmul.scm")
(include-relative "test-framed-reduce.scm")
(include-relative "test-lift.scm")
(include-relative "test-scan.scm")
(include-relative "test-gather.scm")
(include-relative "test-blas.scm")
(include-relative "test-microblas.scm")
(include-relative "test-structural-ops.scm")
(include-relative "test-realization.scm")
(include-relative "test-context.scm")
(include-relative "test-morph-env.scm")
(include-relative "test-im2col.scm")
(include-relative "test-col2im.scm")
(include-relative "test-grad.scm")
(include-relative "test-grad-check.scm")
(include-relative "test-attention.scm")
(include-relative "test-ssa.scm")
(include-relative "test-ssa-function.scm")
(include-relative "test-dry-trace.scm")
(include-relative "test-device-array.scm")
(include-relative "test-where.scm")
(include-relative "test-activation-exec.scm")

(exit (min 255 (test-failure-count)))
