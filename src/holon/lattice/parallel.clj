(ns holon.lattice.parallel
  "Bounded shared worker pool for independent, deterministic chunks.

  Workers are daemon threads created lazily on the first parallel run and
  reused across calls (never a thread per call). The pool is bounded to
  `max-pool-size` threads, never submits more work than the caller resolved
  (the caller caps by chunks/sims), and runs chunks inline when the caller
  is already inside a worker or when only one worker is requested, preventing
  nested oversubscription. Every chunk writes only its own outputs and uses
  its own scratch and RNG stream, so scheduling does not affect results."
  (:require [clojure.string :as str]))

(set! *unchecked-math* true)

(def ^:dynamic *in-worker*
  "True while running a chunk on a pool worker; nested calls run inline."
  false)

(def max-pool-size 8)
(def ^:private worker-prefix "holon-worker-")

(defonce ^:private pool (atom nil))

(defn resolve-default-workers
  "Default worker count from an optional env value and the machine's
  available processors: a positive integer env value wins, otherwise cores."
  [env-value ^long cpus]
  (let [parsed (when (and env-value (not (str/blank? (str env-value))))
                 (parse-long (str/trim (str env-value))))]
    (if (and parsed (pos? (long parsed)))
      (long parsed)
      (max 1 (long cpus)))))

(defn default-workers
  "Default worker count: JOLT_WORKERS when it parses to a positive integer,
  else the machine's available processors."
  []
  (resolve-default-workers (System/getenv "JOLT_WORKERS")
                           (.availableProcessors (Runtime/getRuntime))))

(defn current-worker?
  "Whether this thread is a worker of the shared pool."
  []
  (or *in-worker*
      (str/starts-with? (.getName (Thread/currentThread)) worker-prefix)))

(defn resolve-workers
  "Resolve an explicit worker request (or default) against the number of
  independent tasks available. Always at least 1, capped at `tasks` and the
  pool bound. A caller already inside a worker runs inline (1)."
  [requested ^long tasks]
  (let [tasks (max 1 tasks)]
    (if (current-worker?)
      1
      (let [w (if (some? requested) requested (default-workers))
            w (long w)]
        (max 1 (min w tasks max-pool-size))))))

(defn- thread-factory []
  (let [n (atom 0)]
    (reify java.util.concurrent.ThreadFactory
      (newThread [_ r]
        (let [t (Thread. r)]
          (.setName t (str worker-prefix (swap! n inc)))
          (.setDaemon t true)
          t)))))

(defn- ensure-pool []
  (or @pool
      (locking pool
        (or @pool
            (let [ex (java.util.concurrent.ThreadPoolExecutor.
                      0 max-pool-size 60000
                      java.util.concurrent.TimeUnit/MILLISECONDS
                      (java.util.concurrent.SynchronousQueue.)
                      (thread-factory))]
              (reset! pool ex)
              ex)))))

(defn- await-task [^java.util.concurrent.Future task]
  (try
    (.get task)
    (catch java.util.concurrent.ExecutionException e
      (throw (or (.getCause e) e)))))

(defn run-chunks
  "Run `(f chunk)` for chunk in 0..(dec n-chunks), either inline or on the
  bounded shared pool with `workers` workers (already resolved/capped).
  Chunks are grouped into at most `workers` tasks so the pool creates no
  more threads than requested for this call. A saturated pool runs rejected
  chunk groups on the submitting thread (no rejection errors; chunk results
  stay independent). Task exceptions propagate unwrapped."
  [^long n-chunks ^long workers f]
  (let [n-chunks (max 1 n-chunks)
        workers (max 1 (min workers n-chunks))]
    (if (or (<= workers 1) (<= n-chunks 1) (current-worker?))
      (do (dotimes [i n-chunks] (f i)) nil)
      (let [ex (ensure-pool)
            tasks (object-array workers)
            inline-error (atom nil)]
        (dotimes [w workers]
          (let [from (quot (* w n-chunks) workers)
                to (quot (* (inc w) n-chunks) workers)
                task (fn []
                       (doseq [i (range from to)] (f i)))]
            (try
              (aset tasks w
                    (.submit ex
                             ^java.util.concurrent.Callable
                             (fn [] (task))))
              (catch java.util.concurrent.RejectedExecutionException _
                ;; saturated pool: degrade to caller-runs for this group
                (try
                  (task)
                  (catch Throwable e
                    (reset! inline-error e)))))))
        (dotimes [w workers]
          (when-let [t (aget tasks w)]
            (await-task t)))
        (when-let [e @inline-error]
          (throw e))
        nil))))

(defn worker-pool-live?
  "Whether the shared pool has been created (test/diagnostic helper)."
  []
  (some? @pool))

(defn- live-worker-threads []
  (filter #(str/starts-with? (.getName ^Thread %)
                             worker-prefix)
          (keys (Thread/getAllStackTraces))))

(defn worker-thread-count
  "Live threads belonging to the shared pool (test/diagnostic helper)."
  []
  (count (live-worker-threads)))

(defn shutdown-pool!
  "Stop the shared pool (test helper; the next parallel run recreates it)."
  []
  (when-let [ex @pool]
    (reset! pool nil)
    (.shutdownNow ex)
    (.awaitTermination ex 5 java.util.concurrent.TimeUnit/SECONDS)
    (let [deadline (+ (System/currentTimeMillis) 1000)]
      (while (and (seq (live-worker-threads))
                  (< (System/currentTimeMillis) deadline))
        (Thread/sleep 1))))
  nil)
