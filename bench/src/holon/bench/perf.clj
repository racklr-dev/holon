(ns holon.bench.perf
  "In-repo performance benchmark. Fixed seeds, warmup, and the minimum of N
  timed runs (min is the stable comparison under machine load). Prints min
  and median microseconds per row. Run with:

      jolt -A:bench -m holon.bench.perf"
  (:require [holon.columns.checkpoint :as ck]
            [holon.columns.connections :as conn]
            [holon.columns.metrics :as metrics]
            [holon.columns.temporal-memory :as tm]
            [holon.controller :as ctl]
            [holon.experts.blend :as blend]
            [holon.lattice.model :as lat]
            [holon.lattice.routing :as routing]
            [holon.memory.delta :as delta]
            [holon.memory.gla :as gla]
            [holon.memory.gla.pure :as gla-pure]
            [holon.model.hybrid :as hybrid]
            [holon.model.unified :as u]
            [holon.readout :as ro]
            [holon.rng :as rng]
            [holon.scope.discover :as scope]
            [holon.scope.runtime :as srt]
            [holon.spiking :as spk]
            [holon.store :as store]))

(set! *unchecked-math* true)

(defn bench
  "Run f `warm` times then `n` timed runs; return [min-us median-us]."
  [f warm n]
  (dotimes [_ warm] (f))
  (let [ts (double-array n)]
    (dotimes [i n]
      (let [t0 (System/nanoTime)]
        (f)
        (aset ts i (/ (double (- (System/nanoTime) t0)) 1000.0))))
    (let [sorted (java.util.Arrays/copyOf ts (int n))]
      (java.util.Arrays/sort sorted)
      [(aget sorted 0) (aget sorted (quot n 2))])))

(defn row [label pair]
  (println (format "%-64s min %9.2f us  med %9.2f us"
                   label (double (first pair)) (double (second pair)))))

(defn- bench-tm []
  (println "== temporal memory ==")
  (let [params {:column-count 2048 :cells-per-column 32 :min-threshold 15
                :activation-threshold 15 :reduced-basal-threshold 15
                :sample-size 40 :basal-predicted-segment-decrement 0.01
                :initial-permanence 0.21 :connected-permanence 0.5
                :permanence-increment 0.1 :permanence-decrement 0.1
                :seed 42 :apical-input-size 0}
        r (rng/make-rng 7)
        pats (mapv (fn [_] (long-array (vec (rng/sample-indices r 2048 40)))) (range 12))
        trained (reduce (fn [m _] (reduce (fn [m p] (tm/compute m p nil nil true)) m pats))
                        (tm/reset (tm/sequence-memory params)) (range 4))]
    (row "TM seq compute learn=false 2048x32 w=40 (trained)"
         (bench #(tm/compute trained (nth pats 0) nil nil false) 50 300))
    (let [st (atom trained)]
      (row "TM seq compute learn=true  2048x32 w=40 (trained)"
           (bench #(swap! st (fn [m] (tm/compute m (nth pats 0) nil nil true))) 10 150))))
  (let [params {:column-count 128 :cells-per-column 8 :min-threshold 6
                :activation-threshold 6 :reduced-basal-threshold 6
                :sample-size 8 :initial-permanence 0.5 :connected-permanence 0.6
                :permanence-increment 0.1 :permanence-decrement 0.02
                :seed 42 :apical-input-size 0}
        r (rng/make-rng 3)
        syms (mapv (fn [_] (long-array (vec (rng/sample-indices r 128 12)))) (range 8))
        trained (reduce (fn [m _] (reduce (fn [m p] (tm/compute m p nil nil true)) m syms))
                        (tm/sequence-memory params) (range 4))]
    (row "TM seq compute learn=false 128x8 w=12 (hybrid)"
         (bench #(tm/compute trained (nth syms 0) nil nil false) 50 500))
    (let [st (atom trained)]
      (row "TM seq compute learn=true  128x8 w=12 (hybrid)"
           (bench #(swap! st (fn [m] (tm/compute m (nth syms 0) nil nil true))) 30 300)))
    (row "metrics/burst-rate (128x8)" (bench #(metrics/burst-rate trained) 50 500)))
  (let [r (rng/make-rng 9)
        params {:column-count 32 :cells-per-column 4 :basal-input-size 64
                :apical-input-size 64 :min-threshold 3 :activation-threshold 3
                :reduced-basal-threshold 2 :sample-size 10
                :initial-permanence 0.5 :connected-permanence 0.5
                :permanence-increment 0.1 :permanence-decrement 0.05
                :max-synapses-per-segment 12 :seed 11}
        trained (reduce (fn [m _]
                          (tm/compute-pair
                           m (long-array (vec (rng/sample-indices r 32 8)))
                           (long-array (vec (rng/sample-indices r 64 12)))
                           (long-array (vec (rng/sample-indices r 64 12)))
                           true))
                        (tm/pair-memory params) (range 60))
        cols (long-array (vec (rng/sample-indices r 32 8)))
        bas (long-array (vec (rng/sample-indices r 64 12)))
        ap (long-array (vec (rng/sample-indices r 64 12)))]
    (let [st (atom trained)]
      (row "TM pair compute-pair learn=true 32x4"
           (bench #(swap! st (fn [m] (tm/compute-pair m cols bas ap true))) 20 200))))
  (let [params {:column-count 2048 :cells-per-column 32 :min-threshold 15
                :activation-threshold 15 :reduced-basal-threshold 15
                :sample-size 40 :basal-predicted-segment-decrement 0.01
                :initial-permanence 0.21 :connected-permanence 0.5
                :permanence-increment 0.1 :permanence-decrement 0.1
                :seed 42 :apical-input-size 0}
        r (rng/make-rng 7)
        pats (mapv (fn [_] (long-array (vec (rng/sample-indices r 2048 40)))) (range 12))
        trained (reduce (fn [m _] (reduce (fn [m p] (tm/compute m p nil nil true)) m pats))
                        (tm/reset (tm/sequence-memory params)) (range 4))]
    (row "metrics/burst-rate (2048x32)"
         (bench #(metrics/burst-rate trained) 50 500))))

(defn- bench-gla []
  (println "== GLA ==")
  (let [r (rng/make-rng 3)
        toks32 (vec (repeatedly 32 (fn [] (rng/next-int! r 256))))
        toks48 (vec (repeatedly 48 (fn [] (rng/next-int! r 256))))
        small (gla/init-model {:vocab 256 :d-in 12 :d-k 12 :d-v 12 :seed 1})
        large (gla/init-model {:vocab 256 :d-in 24 :d-k 16 :d-v 16 :seed 1})
        time-model (fn [label model toks n]
                     (row (str "GLA forward    " label)
                          (bench #(gla/forward model toks) 20 n))
                     (let [f (gla/forward model toks)]
                       (row (str "GLA backward   " label)
                            (bench #(gla/backward model f) 20 n)))
                     (let [st (atom model)]
                       (row (str "GLA train-step " label)
                            (bench #(swap! st (fn [m] (:model (gla/train-step! m toks {:lr 0.01})))) 10 n))))]
    (time-model "12/12/12 T=32" small toks32 80)
    (time-model "24/16/16 T=48" large toks48 60)
    (let [gs (gla/init-stream-state small)]
      (row "GLA stream-advance (12/12/12)"
           (bench #(gla/stream-advance small gs 5) 50 500)))
    ;; combined FFN + SWA: native kernels vs the pure-Jolt reference path
    (let [spec-small {:vocab 256 :d-in 12 :d-k 12 :d-v 12 :d-ff 24
                      :swa-window 16 :seed 1}
          spec-large {:vocab 256 :d-in 24 :d-k 16 :d-v 16 :d-ff 32
                      :swa-window 32 :seed 1}
          sm (gla/init-model spec-small)
          pm (gla/init-model spec-small)
          lm (gla/init-model spec-large)
          plm (gla/init-model spec-large)
          sf (gla/forward sm toks32)
          pf (gla-pure/forward pm toks32)
          lf (gla/forward lm toks48)
          plf (gla-pure/forward plm toks48)
          gs-comb (gla/init-stream-state sm)
          n-small-train (let [st (atom sm)]
                          (bench #(swap! st (fn [m] (:model (gla/train-step! m toks32 {:lr 0.01})))) 5 40))
          p-small-train (let [st (atom pm)]
                          (bench #(swap! st (fn [m] (:model (gla-pure/train-step! m toks32 {:lr 0.01})))) 2 5))
          n-large-train (let [st (atom lm)]
                          (bench #(swap! st (fn [m] (:model (gla/train-step! m toks48 {:lr 0.01})))) 3 20))
          p-large-train (let [st (atom plm)]
                          (bench #(swap! st (fn [m] (:model (gla-pure/train-step! m toks48 {:lr 0.01})))) 1 3))]
      (println "-- combined FFN+SWA 12/12/12 dff24 W16 T=32 --")
      (row "GLA combined forward  12/12/12 dff24 W16 T=32"
           (bench #(gla/forward sm toks32) 10 60))
      (row "GLA combined backward 12/12/12 dff24 W16 T=32"
           (bench #(gla/backward sm sf) 10 60))
      (row "GLA combined train    12/12/12 dff24 W16 T=32" n-small-train)
      (row "GLA combined stream   12/12/12 dff24 W16"
           (bench #(gla/stream-advance sm gs-comb 5) 20 200))
      (row "GLA pure forward      12/12/12 dff24 W16 T=32"
           (bench #(gla-pure/forward pm toks32) 2 8))
      (row "GLA pure backward     12/12/12 dff24 W16 T=32"
           (bench #(gla-pure/backward pm pf) 2 8))
      (row "GLA pure train-step   12/12/12 dff24 W16 T=32" p-small-train)
      (println (format "  combined small train-step native/pure speedup (min): %.2fx"
                       (/ (double (first p-small-train)) (double (first n-small-train)))))
      (println "-- combined FFN+SWA 24/16/16 dff32 W32 T=48 --")
      (row "GLA combined forward  24/16/16 dff32 W32 T=48"
           (bench #(gla/forward lm toks48) 5 30))
      (row "GLA combined backward 24/16/16 dff32 W32 T=48"
           (bench #(gla/backward lm lf) 5 30))
      (row "GLA combined train    24/16/16 dff32 W32 T=48" n-large-train)
      (row "GLA pure forward      24/16/16 dff32 W32 T=48"
           (bench #(gla-pure/forward plm toks48) 1 4))
      (row "GLA pure backward     24/16/16 dff32 W32 T=48"
           (bench #(gla-pure/backward plm plf) 1 4))
      (row "GLA pure train-step   24/16/16 dff32 W32 T=48" p-large-train)
      (println (format "  combined large train-step native/pure speedup (min): %.2fx"
                       (/ (double (first p-large-train)) (double (first n-large-train))))))))

(defn- bench-delta-hybrid []
  (println "== delta memory ==")
  (doseq [V [6 256]]
    (let [mem (delta/make-delta-memory V V)
          kv (double-array V) vv (double-array V)]
      (aset kv 1 1.0)
      (aset vv 2 1.0)
      (row (str "delta/read V=" V " one-hot key")
           (bench #(delta/read mem kv) 20 300))
      (row (str "delta/observe! V=" V " one-hot key/value")
           (bench #(delta/observe! mem kv vv 0.8 1.0) 20 300))))
  (println "== hybrid step-token ==")
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
              [0 1 2 4 5 3 0 1 2 4 5 3]
              [5 4 3 2 1 0 5 4 3 2 1 0]]
        h6 (hybrid/train (hybrid/make-hybrid {:vocab 6 :seed 61}) seqs 15)]
    (let [st (atom h6)]
      (row "hybrid step-token vocab=6 (TM128x8+delta6+pool) learn=true"
           (bench #(swap! st (fn [hh] (first (hybrid/step-token hh 2 [0 1 2] 3 true)))) 30 300))))
  (let [st (atom (hybrid/make-hybrid {:vocab 256 :seed 61}))]
    (row "hybrid step-token vocab=256 no GLA learn=true"
         (bench #(swap! st (fn [hh] (first (hybrid/step-token hh 2 [0 1 2] 3 true)))) 15 120)))
  (let [g16 (gla/init-model {:vocab 256 :d-in 12 :d-k 12 :d-v 12 :seed 1})
        st (atom (hybrid/make-hybrid {:vocab 256 :seed 61 :gla g16}))]
    (row "hybrid step-token vocab=256 + GLA expert learn=true"
         (bench #(swap! st (fn [hh] (first (hybrid/step-token hh 2 [0 1 2] 3 true)))) 5 60))))

(defn- bench-unified []
  (println "== unified ==")
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
              [0 1 2 4 5 3 0 1 2 4 5 3]
              [5 4 3 2 1 0 5 4 3 2 1 0]]
        u0 (u/make-unified {:hybrid-opts {:vocab 6 :seed 61}
                            :scope-opts {:n 128}
                            :lattice-cfg {:channels 2}})
        ur (:unified (u/run u0 seqs 12))
        u6 (u/reset-sequence ur)]
    (let [ust (atom u6)
          r (rng/make-rng 5)
          stream (vec (repeatedly 3000 (fn [] (rng/next-int! r 6))))
          idx (atom 0)]
      (row "unified step! vocab=6 (warmed 12 epochs) learn=true"
           (bench #(let [k (mod (swap! idx inc) 3000)]
                     (swap! ust (fn [uu] (first (u/step! uu (nth stream k) true)))))
                  50 200))))
  (let [r (rng/make-rng 7)
        toks (vec (repeatedly 2500 (fn [] (rng/next-int! r 256))))
        u256 (u/reset-sequence
              (:unified (u/run (u/make-unified {:hybrid-opts {:vocab 256 :seed 61}
                                                :scope-opts {:n 128}
                                                :lattice-cfg {:channels 1}})
                               [(subvec toks 0 1500)] 1)))
        st (atom u256)
        idx (atom 0)]
    (let [umodel (get-in @st [:runtime :model])
          uscope (get-in @st [:runtime :scope])
          urt (:runtime @st)
          ctrl (:controller @st)
          syms (:symbols (:hybrid @st))
          sidx (atom 0)
          cn (first (filterv #(seq (:children %)) (:nodes umodel)))
          fn1 (first (filterv #(= 0 (:level %)) (:nodes umodel)))
          ids [(:id fn1) (:id cn)]
          obs1 {(:id fn1) (double-array [1.0])
                (:id cn) (double-array [1.0])}]
      (row "  scope/observe! (12-bit SDR, warmed scope)"
           (bench #(scope/observe! uscope (nth syms (mod (swap! sidx inc) (count syms))))
                  20 200))
      (row "  srt/prepare! (scope observe + attach + link-child!)"
           (bench #(srt/prepare! urt (nth syms (mod (swap! sidx inc) (count syms))))
                  20 200))
      (row "  lat/link-child! idempotent"
           (bench #(lat/link-child! umodel (:id cn) (:id fn1)) 20 200))
      (row "  lat/observe! sparse :active [fine coarse]"
           (bench #(lat/observe! umodel 0 obs1 {:active ids}) 20 200))
      (row "  lat/predict-rates ids=[fine coarse]"
           (bench #(lat/predict-rates umodel ids) 20 200))
      (row "  lat/emergent-features [coarse]"
           (bench #(lat/emergent-features umodel [(:id cn)]) 20 200))
      (row "  lat/forecast sims=16 nodes=[fine]"
           (bench #(lat/forecast umodel {:sims 16 :seed 3 :nodes [(:id fn1)]}) 10 50))
      (row "  routing/active-nodes controller model ids"
           (bench #(routing/active-nodes ctrl umodel ids) 20 200))
      (row "  metrics/burst-rate on hybrid TM (128x8)"
           (bench #(metrics/burst-rate (:tm (:hybrid @st))) 20 300)))
    (row "unified step! vocab=256 (1500-token warm state) learn=true"
         (bench #(let [k (mod (swap! idx inc) 1000)]
                   (swap! st (fn [uu] (first (u/step! uu (nth toks k) true)))))
               10 40))))

(defn- bench-misc []
  (println "== misc ==")
  (let [rd (ro/make-readout 256 1024)
        act (long-array [1 5 9 17 33 41 55 70 88 99 120 140])]
    (row "readout/predict 256 classes, 1024 inputs, 12 active"
         (bench #(ro/predict rd act) 50 500))
    (row "readout/observe! same" (bench #(ro/observe! rd act 3 0.15) 50 500)))
  (let [pool (blend/make-pool 3)
        p (double-array (repeat 256 (/ 1.0 256.0)))
        ps [p p (aclone p)]]
    (row "blend/pool-probs 3 experts x 256 classes"
         (bench #(blend/pool-probs pool ps) 50 500))
    (row "blend/observe! same" (bench #(blend/observe! pool ps 3) 50 500)))
  (let [ctrl (ctl/make-controller {:max-experts 3})
        cands [{:id 0 :weight 0.4 :uncertainty 0.3}
               {:id 1 :weight 0.3 :uncertainty 0.2}
               {:id 2 :weight 0.2 :uncertainty 0.5}]]
    (row "controller/select-experts 3 candidates"
         (bench #(ctl/select-experts ctrl cands nil) 50 1000)))
  (let [x (double-array 256)]
    (dotimes [i 256] (aset x i (- (Math/sin (* 0.1 i)) 0.2)))
    (let [{:keys [counts]} (spk/adaptive-threshold x 3.0)
          enc (spk/bitwise-spikes counts {:bidirectional? true})
          w (double-array (* 256 12))]
      (row "spiking adaptive-threshold 256"
           (bench #(spk/adaptive-threshold x 3.0) 20 300))
      (row "spiking bitwise-spikes (256, bidirectional)"
           (bench #(spk/bitwise-spikes counts {:bidirectional? true}) 20 300))
      (row "spiking spike-accumulate 256->12"
           (bench #(spk/spike-accumulate enc w 12 256) 20 300))))
  (let [params {:column-count 2048 :cells-per-column 32 :min-threshold 15
                :activation-threshold 15 :reduced-basal-threshold 15
                :sample-size 40 :basal-predicted-segment-decrement 0.01
                :initial-permanence 0.21 :connected-permanence 0.5
                :permanence-increment 0.1 :permanence-decrement 0.1
                :seed 42 :apical-input-size 0}
        r (rng/make-rng 7)
        pats (mapv (fn [_] (long-array (vec (rng/sample-indices r 2048 40)))) (range 12))
        trained (reduce (fn [m _] (reduce (fn [m p] (tm/compute m p nil nil true)) m pats))
                        (tm/reset (tm/sequence-memory params)) (range 4))
        {:keys [meta data]} (ck/encode-tm trained)]
    (row "checkpoint encode-tm (2048x32 trained)"
         (bench #(ck/encode-tm trained) 5 20))
    (row "checkpoint decode-tm (2048x32 trained)"
         (bench #(ck/decode-tm meta data) 5 20))))

(defn run-all []
  (println "Holon performance bench (min/median microseconds; fixed seeds)")
  (bench-tm)
  (bench-gla)
  (bench-delta-hybrid)
  (bench-unified)
  (bench-misc)
  (println "PERF BENCH DONE")
  (flush))

(defn -main [& _]
  (run-all))
