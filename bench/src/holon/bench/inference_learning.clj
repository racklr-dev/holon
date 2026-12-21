(ns holon.bench.inference-learning
  "Stage 3 benchmark: online coupling/precision learning recovery on a
  nonstationary context switch, 10k-step precision/count bounds and latency,
  coupling-count transfer across split/merge partitions, shock/damage/CUSUM
  control-precision response and tree-free-energy-driven hierarchy spawn.
  Deterministic apart from measured wall-clock latency.
  Runner: jolt -A:bench -m holon.bench.inference-learning [out-dir]."
  (:require [clojure.java.io :as io]
            [holon.agent.grounding :as grounding]
            [holon.agent.hierarchy :as h]
            [holon.agent.hierarchy-consolidation :as hcons]
            [holon.agent.hierarchy-transfer :as htransfer]
            [holon.agent.inference :as inf]
            [holon.agent.inference-control :as ctrl]
            [holon.agent.inference-learning :as learn]
            [holon.agent.semimarkov :as sm]
            [holon.canonical :as canon]))

(set! *unchecked-math* true)

(def default-out-dir "bench/results/inference-learning")

(defn- approx? [a b tol]
  (< (Math/abs (- (double a) (double b))) (double tol)))

(defn- two-level-model []
  (inf/make-model
   {:sizes [2 2]
    :G [[[0.5 0.5] [0.5 0.5]]]
    :precisions [1.0]
    :pi0 1.0 :lambda 0.2 :min-pi 0.05 :max-pi 5.0
    :step-size 0.2 :max-sweeps 1 :max-backtracks 4
    :coupling-forget 0.9 :coupling-prune 1.0e-12}))

(defn- now-ms [] (/ (double (System/nanoTime)) 1000000.0))

(defn- phase-psi [phase]
  (if (= phase :a)
    [[2.0 0.0] [2.0 0.0]]
    [[0.0 2.0] [0.0 2.0]]))

(defn- learner-summary-values [learner]
  (let [m (:metrics learner)]
    {:precision (vec (get-in learner [:model :precisions]))
     :coupling-counts (first (get-in learner [:model :coupling-counts]))
     :cumulative-free-energy (double (:cumulative-free-energy m 0.0))
     :shock? (boolean (:shock? m))
     :pi-control (double (:pi-control m 0.0))}))

(defn- run-phase [learner phase n]
  (reduce (fn [l _]
            (:learner (learn/observe-step
                       l {:log-psi (phase-psi phase)})))
          learner (range (long n))))

(defn- switch-probes [learner frozen n]
  (loop [i 0 l learner fz [] ad []]
    (if (>= i (long n))
      {:learner l :frozen-fe fz :adaptive-fe ad}
      (let [out (learn/observe-step l {:log-psi (phase-psi :b)})
            l' (:learner out)
            ff (double (:free-energy (inf/tree-bp frozen (phase-psi :b))))
            fa (double (:free-energy (:result out)))]
        (recur (inc i) l' (conj fz ff) (conj ad fa))))))

(defn- first-recovery [frozen-fe adaptive-fe target]
  (first (keep-indexed
          (fn [idx [fz ad]]
            (when (> (- (double fz) (double ad)) (double target))
              (inc idx)))
          (map vector frozen-fe adaptive-fe))))

(defn- nonstationary-recovery []
  (let [learner0 (learn/make-learner
                  {:model (two-level-model) :coupling-forget 0.9
                   :dwell-innovation 0.1 :precision-sweeps 1})
        t0 (now-ms) l-a (run-phase learner0 :a 120)
        res (switch-probes l-a (:model l-a) 160)
        t1 (now-ms)
        fz (:frozen-fe res) ad (:adaptive-fe res)
        rec (first-recovery fz ad 0.08) final-l (:learner res)
        init-gap (- (double (first fz)) (double (first ad)))
        final-gap (- (double (last fz)) (double (last ad)))]
    {:recovery-step (or rec 160) :recovered? (some? rec)
     :initial-free-energy-gap init-gap :final-free-energy-gap final-gap
     :final-log-G (first (:log-G (:model final-l)))
     :phase-a-log-G (first (:log-G (:model l-a)))
     :final-precision (vec (:precisions (:model final-l)))
     :calibration {:brier (Math/abs final-gap)
                   :free-energy-improvement init-gap}
     :latency-ms (/ (- t1 t0) (double (+ 120 160)))}))

(defn- loop-bounds [l steps]
  (loop [i 0 l l min-p Double/POSITIVE_INFINITY max-p 0.0 bad 0]
    (if (>= i (long steps))
      {:learner l :min-p min-p :max-p max-p :bad bad}
      (let [psi (phase-psi (if (even? i) :a :b))
            out (learn/observe-step l {:log-psi psi})
            l' (:learner out)
            p (double (first (get-in l' [:model :precisions])))]
        (recur (inc i) l'
               (min min-p p) (max max-p p)
               (if (and (canon/finite-number? p) (<= 0.05 p 5.0))
                 bad (inc bad)))))))

(defn- long-run-bounds []
  (let [l0 (learn/make-learner {:model (two-level-model)
                                :precision-sweeps 1})
        t0 (now-ms)
        {:keys [learner min-p max-p bad]} (loop-bounds l0 10000)
        t1 (now-ms)]
    {:steps 10000
     :min-precision min-p
     :max-precision max-p
     :bound-violations bad
     :stable? (zero? (long bad))
     :final-timestep (long (:timestep learner))
     :latency-ms (- t1 t0)
     :per-step-us (/ (* (- t1 t0) 1000.0) 10000.0)}))

(defn- full-partition [m2b]
  (let [b2m (reduce-kv (fn [m micro basin]
                         (update m basin (fnil conj []) micro))
                       {} m2b)
        basins (into {} (for [[b ms] b2m]
                          [b {:id b :members (vec ms) :size (count ms)
                              :confidence 1.0}]))]
    {:schema-version 1 :type :partition
     :micro->basin m2b :basin->micros b2m :basins basins
     :adjacency {} :portals {}
     :metrics {:n-micro (count m2b) :n-basins (count b2m)
               :micro-diameter 1 :basin-diameter 1
               :internal-dwell-ratio 0.9 :boundary-flux 0.1
               :spectral-gap 0.2 :timescale-separation 2.0}
     :status :partition
     :canonical-order (canon/sort-canonical (keys m2b))}))

(defn- total-mass [model]
  (reduce + 0.0 (vals (first (:coupling-counts model)))))

(defn- transfer-cases [old-part split-part merge-part m0]
  {:split (learn/transfer-across-partition
           m0 {:old-partition old-part :old-parents [:a :b]
               :new-partition split-part :new-parents [:a1 :a2 :b]})
   :merged (learn/transfer-across-partition
            m0 {:old-partition old-part :old-parents [:a :b]
                :new-partition merge-part :new-parents [:m]})})

(defn- transfer-benchmark []
  (let [old-part (full-partition {:m0 :a :m1 :a :m2 :b :m3 :b})
        split-part (full-partition {:m0 :a1 :m1 :a2 :m2 :b :m3 :b})
        merge-part (full-partition {:m0 :m :m1 :m :m2 :m :m3 :m})
        m0 (assoc (two-level-model) :coupling-counts
                  [{[0 0] 2.0 [0 1] 4.0 [1 0] 6.0 [1 1] 8.0}])
        t0 (now-ms)
        {:keys [split merged]} (transfer-cases old-part split-part
                                               merge-part m0)
        t1 (now-ms)
        before (total-mass m0)
        split-after (total-mass (:model split))
        merge-after (total-mass (:model merged))]
    {:mass-before before :split-mass split-after :merge-mass merge-after
     :mass-error (max (Math/abs (- before split-after))
                      (Math/abs (- before merge-after)))
     :split-parent-count (long (get-in split [:model :sizes 1]))
     :merge-parent-count (long (get-in merged [:model :sizes 1]))
     :transfer-map (htransfer/partition-transfer-map old-part split-part {})
     :latency-ms (- t1 t0)}))

(defn- shock-metrics [learner psi extra]
  (:metrics (learn/observe-step learner (merge {:log-psi psi} extra))))

(defn- shock-benchmark []
  (let [l0 (learn/make-learner {:model (two-level-model)
                                :precision-sweeps 1})
        psi [[0.2 -0.1] [-0.3 0.4]]
        normal (shock-metrics l0 psi {})
        damage (shock-metrics l0 psi {:damage 1.0})
        region (shock-metrics
                l0 psi {:regions {:channel-calibration
                                  {:c {:regime :shock}}}})
        cusum (shock-metrics l0 psi {:shock-residual 6.0})]
    {:base-pi-control (double (:pi-control normal))
     :damage-pi-control (double (:pi-control damage))
     :damage-shock? (boolean (:shock? damage))
     :region-pi-control (double (:pi-control region))
     :region-shock? (boolean (:shock? region))
     :cusum-pi-control (double (:pi-control cusum))
     :cusum-shock? (boolean (:shock? cusum))
     :shock-ratio (/ (double (:pi-control damage))
                     (max 1.0e-12 (double (:pi-control normal))))}))

(defn- outcome-schema []
  (grounding/make-outcome-schema
   [{:id :energy :setpoint 1.0 :range [0.5 1.0] :weight 1.0
     :exponent 1.0 :floor 0.1}] []))

(defn- corridor-partition []
  (let [A [:basin :a] B [:basin :b] C [:basin :c] D [:basin :d]
        m2b {:a A :b B :c C :d D}
        part (full-partition m2b)]
    (assoc part :adjacency {A #{B} B #{A C} C #{B D} D #{C}})))

(defn- seed-row [model state next n]
  (reduce (fn [m _]
            (sm/observe-option m state (sm/stay-option-id state) next 0 1))
          model (range (long n))))

(defn- corridor-model [model]
  (let [A [:basin :a] B [:basin :b] C [:basin :c] D [:basin :d]]
    (-> model
        (seed-row A A 2) (seed-row A B 10)
        (seed-row B A 10) (seed-row B B 2) (seed-row B C 1)
        (seed-row C B 1) (seed-row C C 2) (seed-row C D 10)
        (seed-row D C 10) (seed-row D D 2))))

(defn- free-energy-coord []
  (let [cfg (h/merge-config
             {:max-levels 3 :spawn-max-levels 3 :spawn-min-evidence 4
              :min-evidence-observations 4 :consolidation-interval 100
              :min-basin-size 2 :min-clusters 2 :max-clusters 2
              :min-timescale-separation 1.2 :min-dwell-ratio 0.5
              :max-boundary-flux 0.5 :min-edge-count 1.0
              :partition-hysteresis {:cadences 1 :min-overlap 0.5}
              :level-horizon 2 :forget 1.0
              :duration-prior {:shape 10.0 :rate 1.0}})
        c0 (h/make-coordinator
            {:config cfg :outcome-schema (outcome-schema)
             :registry (grounding/make-state-registry {:max-active 16})
             :actions 2})
        c1 (h/attach-partition c0 (corridor-partition) {:current-micro :a})
        c2 (update-in c1 [:levels 1 :semimarkov] corridor-model)]
    c2))

(defn- free-energy-step [coord fuel]
  (h/step coord
          {:prev-state-id :a :next-state-id :a :reward 0.0
           :need-deltas {} :events [] :action 0
           :drive-features {:needs {} :total-drive 0.0}
           :uncertainty 0.0 :damage 0.0 :preferences [0.0 0.0 0.0]
           :tree-free-energy (double fuel)}))

(defn- growth-benchmark []
  (let [c0 (free-energy-coord)
        fuel-seq [0.0 1.0 1.0 1.0 1.0]
        c-fuel0 (reduce free-energy-step c0 fuel-seq)
        c-none0 (reduce free-energy-step c0 (repeat 5 0.0))
        t0 (now-ms)
        c-fuel2 (h/consolidate
                 (reduce free-energy-step c0 fuel-seq))
        t1 (now-ms)
        c-fuel (h/consolidate c-fuel0)
        c-none (h/consolidate c-none0)]
    {:fuel-status (get-in c-fuel [:spawn :last-result :status])
     :fuel-levels (count (:levels c-fuel))
     :no-fuel-status (get-in c-none [:spawn :last-result :status])
     :no-fuel-levels (count (:levels c-none))
     :spawned? (= :spawned (get-in c-fuel [:spawn :last-result :status]))
     :evidence-window (get-in c-fuel [:spawn :evidence-window])
     :latency-ms (- t1 t0)
     :repeat-status (get-in c-fuel2 [:spawn :last-result :status])}))

(defn run-all
  "Run all Stage 3 learning benchmarks; returns summary map."
  []
  {:schema-version 1
   :benchmark :inference-learning
   :nonstationary-recovery (nonstationary-recovery)
   :long-run (long-run-bounds)
   :transfer (transfer-benchmark)
   :shock (shock-benchmark)
   :growth (growth-benchmark)})

(defn run-and-write!
  "Write canonical summary.edn under out-dir and return summary."
  ([out-dir] (run-and-write! out-dir (run-all)))
  ([out-dir summary]
   (io/make-parents (str out-dir "/summary.edn"))
   (spit (str out-dir "/summary.edn")
         (str (canon/canonical-edn summary) "\n"))
   summary))

(defn- print-summary [s]
  (println "Inference-learning benchmark written")
  (println "recovery" (select-keys (:nonstationary-recovery s)
                                  [:recovery-step :recovered?
                                   :final-free-energy-gap :latency-ms]))
  (println "long-run" (select-keys (:long-run s)
                                  [:min-precision :max-precision
                                   :bound-violations :stable?
                                   :latency-ms :per-step-us]))
  (println "transfer" (select-keys (:transfer s)
                                  [:mass-error :split-parent-count
                                   :merge-parent-count :latency-ms]))
  (println "shock" (select-keys (:shock s)
                                [:base-pi-control :damage-pi-control
                                 :region-pi-control :cusum-pi-control
                                 :shock-ratio]))
  (println "growth" (select-keys (:growth s)
                                 [:fuel-status :no-fuel-status
                                  :spawned? :latency-ms]))
  (flush))

(defn -main [& args]
  (let [out-dir (or (first args) default-out-dir)
        s (run-and-write! out-dir)]
    (println (str "Summary: " out-dir "/summary.edn"))
    (print-summary s)))
