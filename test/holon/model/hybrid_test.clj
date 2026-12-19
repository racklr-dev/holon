(ns holon.model.hybrid-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.columns.metrics :as metrics]
            [holon.columns.temporal-memory :as tm]
            [holon.controller :as ctl]
            [holon.lattice.calibrate :as cal]
            [holon.experts.blend :as blend]
            [holon.memory.gla :as gla]
            [holon.model.hybrid :as hybrid]
            [holon.model.unified]))

(deftest hybrid-leans-on-the-expert-that-can-use-context
  (testing "on context-dependent sequences a transition-only delta memory cannot
            resolve the branch, so the pool shifts weight to the temporal-memory
            expert and the hybrid beats the delta expert alone"
    (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
                [0 1 2 4 5 3 0 1 2 4 5 3]]
          h0 (hybrid/make-hybrid {:vocab 6 :seed 61})
          h (hybrid/train h0 seqs 25)
          ev (hybrid/evaluate h seqs)
          w (blend/weights (:pool h))]
      (is (> (aget w 0) 0.7) (str "TM weight " (aget w 0) " delta weight " (aget w 1)))
      (is (< (aget w 1) 0.3) (str "delta weight " (aget w 1)))
      (is (< (:hybrid-loss ev) (:delta-loss ev))
          (str "hybrid loss " (:hybrid-loss ev) " delta loss " (:delta-loss ev)))
      (is (<= (:hybrid-loss ev) (+ (:tm-loss ev) 1e-9))
          (str "hybrid loss " (:hybrid-loss ev) " tm loss " (:tm-loss ev)))
      (is (> (:accuracy ev) 0.85) (str "hybrid accuracy " (:accuracy ev))))))

(deftest hybrid-can-pool-a-pretrained-gla-expert
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
              [0 1 2 4 5 3 0 1 2 4 5 3]
              [5 4 3 2 1 0 5 4 3 2 1 0]]
        gla-model (reduce (fn [m _]
                            (reduce (fn [m s]
                                      (:model (gla/train-step! m s {:lr 0.05})))
                                    m seqs))
                          (gla/init-model {:vocab 6 :d-in 8 :d-k 6 :d-v 4 :seed 5})
                          (range 300))
        h0 (hybrid/make-hybrid {:vocab 6 :seed 61 :gla gla-model})
        h (hybrid/train h0 seqs 25)
        ev (hybrid/evaluate h seqs)
        w (blend/weights (:pool h))]
    (is (= 3 (alength w)))
    (is (>= (aget w 2) 0.5) (str "GLA weight " (aget w 2) " weights " (vec w)))
    (is (<= (:hybrid-loss ev) (+ (:gla-loss ev) 1e-9))
        (str "hybrid " (:hybrid-loss ev) " gla " (:gla-loss ev)))
    (is (> (:accuracy ev) 0.9) (str "accuracy " (:accuracy ev)))))

(deftest controller-restricts-the-active-expert-set
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
              [0 1 2 4 5 3 0 1 2 4 5 3]
              [5 4 3 2 1 0 5 4 3 2 1 0]]
        gla-model (reduce (fn [m _]
                            (reduce (fn [m s]
                                      (:model (gla/train-step! m s {:lr 0.05})))
                                    m seqs))
                          (gla/init-model {:vocab 6 :d-in 8 :d-k 6 :d-v 4 :seed 5})
                          (range 300))
        controller (ctl/make-controller {:max-experts 1 :uncertainty-weight 0.0 :cost-weight 0.0})
        h0 (hybrid/make-hybrid {:vocab 6 :seed 61 :gla gla-model :controller controller})
        h (hybrid/train h0 seqs 25)
        ev (hybrid/evaluate h seqs)
        w (blend/weights (:pool h))]
    (is (= 1.0 (:mean-active ev)) "only one expert runs per token under the budget")
    (is (>= (aget w 2) 0.5) (str "GLA weight " (aget w 2)))
    (is (> (:accuracy ev) 0.9) (str "accuracy " (:accuracy ev)))
    (is (<= (:hybrid-loss ev) (+ (:gla-loss ev) 1e-9))
        (str "hybrid " (:hybrid-loss ev) " gla " (:gla-loss ev)))))

(deftest controller-sweeps-scale-with-prediction-uncertainty
  (let [controller (ctl/make-controller {:max-sweeps 3 :sweep-threshold 0.2})
        h0 (hybrid/make-hybrid {:vocab 6 :seed 61 :controller controller})
        [_ info] (hybrid/step-token h0 nil [] 0 false)
        sweeps (:sweeps info)]
    (is (<= 1 sweeps 3))
    (is (pos? (:uncertainty info)))
    (is (> sweeps 1) (str "uniform early prediction spends extra sweeps: " sweeps))
    (let [h1 (hybrid/train h0 [[0 1 2 3 4 5 0 1 2 3 4 5]] 20)
          [_ info2] (hybrid/step-token h1 nil [] 0 false)]
      (is (<= 1 (:sweeps info2) 3))
      (is (<= 1 (:sweeps info2) (long (:max-sweeps controller)))))))


(deftest temperature-and-calibrator-change-issued-mixture
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
              [0 1 2 4 5 3 0 1 2 4 5 3]
              [5 4 3 2 1 0 5 4 3 2 1 0]]
        fresh (fn [] (hybrid/train (hybrid/make-hybrid {:vocab 6 :seed 61}) seqs 30))
        advance (fn [h tok] (first (hybrid/step-token h nil [] tok false)))
        h-base (fresh)
        h-flat (fresh)
        h-cal (assoc (fresh) :calibrator (cal/make-calibrator {:a 0.3 :b -1.0}))
        prefix [0 1 2 3 4]
        run-prefix (fn [h]
                     (reduce (fn [h tok]
                               (second (hybrid/step-token h nil prefix tok false)))
                             h prefix))
        [_ base] (hybrid/step-token (reduce advance h-base prefix) nil prefix 5 false)
        [_ flat] (hybrid/step-token (reduce advance h-flat prefix) nil prefix 5 false
                                    {:mix-temperature 2.0})
        energy (fn [^doubles p]
                 (loop [i 0 s 0.0]
                   (if (< i (alength p)) (recur (inc i) (+ s (* (aget p i) (aget p i)))) s)))
        max-prob (fn [^doubles p]
                   (loop [i 0 m 0.0] (if (< i (alength p)) (recur (inc i) (max m (aget p i))) m)))]
    (is (> (max-prob ^doubles (:mix base)) 0.5)
        "the trained mixture used in the test is non-uniform")
    (is (not= (vec (:mix base)) (vec (:mix flat))))
    (is (< (energy ^doubles (:mix flat)) (energy ^doubles (:mix base)))
        "higher temperature flattens the issued distribution")
    (is (< (max-prob ^doubles (:mix flat)) (max-prob ^doubles (:mix base))))
    ;; low-q calibrator must preserve the argmax across contexts
    (doseq [tok (range 6)]
      (let [h-prefix (reduce advance h-cal prefix)
            [_ info] (hybrid/step-token h-prefix nil prefix tok false)
            argmax (fn [^doubles p]
                     (loop [i 1 bi 0 bv (aget p 0)]
                       (if (< i (alength p))
                         (if (> (aget p i) bv) (recur (inc i) i (aget p i)) (recur (inc i) bi bv))
                         bi)))]
        (is (= (argmax ^doubles (:pre-calibration-mix info))
               (argmax ^doubles (:mix info)))
            (str "low-q calibration flipped argmax for token " tok))
        (is (not= (:pre-calibration-confidence info) (:calibrated-confidence info)))))))

(deftest native-mixture-helpers-match-reference-values
  (let [h0 (hybrid/make-hybrid {:vocab 6 :seed 61 :calibrator (cal/make-calibrator {})})
        seq [0 1 2 3 4 5 0 1 2 3 4 5]
        [h1] (hybrid/run-sequence h0 seq 3)
        info (loop [i 0 h h1 prev 4 ctx [0 1 2] last-info nil]
               (if (< i 12)
                 (let [[h' info] (hybrid/step-token h prev ctx (nth seq i) true)]
                   (recur (inc i) h' (nth seq i) (conj ctx (nth seq i)) info))
                 last-info))
        expected [0.05528714586929885 0.029378120138051807 0.029378120138051807
                  0.029378120138051807 0.029378120138051807 0.8272003735784937]]
    (doseq [[e a] (map vector expected (vec ^doubles (:mix info)))]
      (is (< (Math/abs (- (double e) (double a))) 1e-12)))))

(deftest private-helper-non-finite-behavior-matches-clojure-semantics
  (let [max-prob (var-get #'holon.model.hybrid/max-prob)
        apply-temp (var-get #'holon.model.hybrid/apply-temperature)
        recal (var-get #'holon.model.hybrid/recalibrate-top)
        smix (var-get #'holon.model.hybrid/selected-mix)
        nan-probs (double-array [0.2 Double/NaN 0.5])
        inf-probs (double-array [0.2 Double/POSITIVE_INFINITY 0.5])
        ninf-probs (double-array [0.2 Double/NEGATIVE_INFINITY 0.5])]
    (is (not= (max-prob nan-probs) (max-prob nan-probs)))
    (is (= Double/POSITIVE_INFINITY (max-prob inf-probs)))
    (is (= 0.5 (max-prob ninf-probs)))
    (let [out (apply-temp nan-probs 2.0)]
      (is (every? #(not= % %) (vec out))))
    (let [out (apply-temp inf-probs 2.0)]
      (is (zero? (aget out 0)))
      (is (not= (aget out 1) (aget out 1)))
      (is (zero? (aget out 2))))
    (let [out (apply-temp ninf-probs 0.5)]
      (is (< (Math/abs (- 0.13793103448275862 (aget out 0))) 1e-15))
      (is (zero? (aget out 1)))
      (is (< (Math/abs (- 0.8620689655172413 (aget out 2))) 1e-15)))
    (let [out (recal nan-probs 0.7)]
      (is (< (Math/abs (- 0.12 (aget out 0))) 1e-12))
      (is (not= (aget out 1) (aget out 1)))
      (is (< (Math/abs (- 0.7 (aget out 2))) 1e-12)))
    (let [out (recal nan-probs Double/NaN)]
      (is (every? #(not= % %) (vec out))))
    (let [out (recal inf-probs 0.7)]
      (is (< (Math/abs (- 0.2 (aget out 0))) 1e-15))
      (is (= Double/POSITIVE_INFINITY (aget out 1)))
      (is (< (Math/abs (- 0.5 (aget out 2))) 1e-15)))
    (let [out (recal ninf-probs 0.7)]
      (is (< (Math/abs (- 0.12 (aget out 0))) 1e-12))
      (is (= Double/NEGATIVE_INFINITY (aget out 1)))
      (is (< (Math/abs (- 0.7 (aget out 2))) 1e-12)))
    (let [experts [(double-array [0.2 0.3 0.5])
                   (double-array [0.1 0.2 0.7])
                   (double-array [0.3 0.3 0.4])]]
      (let [out (smix (double-array [0.3 Double/NaN 0.5]) experts [0 1 2] 3)]
        (is (every? #(not= % %) (vec out))))
      (let [out (smix (double-array [0.3 Double/POSITIVE_INFINITY 0.5]) experts [0 1 2] 3)]
        (is (every? #(not= % %) (vec out))))
      (let [out (smix (double-array [0.0 0.0 0.0]) experts [0 1 2] 3)]
        (is (< (Math/abs (- (/ 1.0 3.0) (aget out 0))) 1e-15))))))


(deftest pool-options-thread-through-hybrid-and-unified
  (is (= {:discount 0.995 :temper 1.0} (hybrid/pool-options {})))
  (is (= {:discount 0.9 :temper 0.25} (hybrid/pool-options {:pool-discount 0.9 :pool-temper 0.25})))
  (let [h0 (hybrid/make-hybrid {:vocab 6 :seed 61})
        h1 (hybrid/make-hybrid {:vocab 6 :seed 61 :pool-temper 0.5 :pool-discount 0.9})]
    (is (= 0.995 (:discount (:pool h0))))
    (is (= 1.0 (:temper (:pool h0))))
    (is (= 0.9 (:discount (:pool h1))))
    (is (= 0.5 (:temper (:pool h1))))
    (let [u0 (holon.model.unified/make-unified {:hybrid-opts {:vocab 6 :seed 61 :pool-temper 0.25 :pool-discount 0.92}})]
      (is (= 0.92 (get-in u0 [:hybrid :pool :discount])))
      (is (= 0.25 (get-in u0 [:hybrid :pool :temper]))))))


(defn- hybrid-pred-cols [h]
  (let [model (:tm h)
        cpc (tm/get-cells-per-column model)
        p (tm/get-next-predicted-cells model)]
    (vec (sort (distinct (map #(quot (long %) cpc) (vec p)))))))

(deftest apical-context-disambiguates-ambiguous-basal-task
  (let [seqs [[0 1 2 3] [4 5 2 6]]
        run (fn [seed apo]
              (let [h0 (hybrid/make-hybrid {:vocab 8 :seed seed :sym-width 5
                                            :cells-per-column 1
                                            :apical-input-size apo
                                            :apical-source :prev-context})
                    h (hybrid/train h0 seqs 25)
                    syms (:symbols h)
                    eval-prefix
                    (fn [prefix next-tok]
                      (let [[h2 _]
                            (reduce (fn [[hh prev ctx] x]
                                      (let [[h' _] (hybrid/step-token hh prev ctx x false)]
                                        [h' x (conj ctx x)]))
                                    [h nil []] prefix)
                            pc (set (hybrid-pred-cols h2))
                            want (set (vec (nth syms next-tok)))]
                        (if (and (seq pc) (= pc want)) 1.0 0.0)))]
                (/ (+ (eval-prefix [0 1 2] 3) (eval-prefix [4 5 2] 6)) 2.0)))
        seeds [1 2 3 4 5]
        with-apical (mapv #(run % 128) seeds)
        without-apical (mapv #(run % 0) seeds)]
    (is (every? #(>= (double %) 0.999) with-apical)
        (str "apical on accuracies " with-apical))
    (is (every? #(<= (double %) 1e-9) without-apical)
        (str "basal-only accuracies " without-apical))
    (is (every? true? (map #(> (double %1) (double %2)) with-apical without-apical))
        "apical disambiguates on every seed")))

(deftest apical-off-is-default-and-first-token-has-empty-apical
  (let [spec {:vocab 6 :seed 61}
        h-default (hybrid/make-hybrid spec)
        h-explicit (hybrid/make-hybrid (assoc spec :apical-input-size 0))
        [_ i1] (hybrid/step-token h-default nil [] 1 true)
        [_ i2] (hybrid/step-token h-explicit nil [] 1 true)]
    (is (= 0 (get-in h-default [:tm :params :apical-input-size])))
    (is (= 0 (get-in h-explicit [:tm :params :apical-input-size])))
    (is (not (contains? i1 :apical-input)))
    (is (= (vec ^doubles (:mix i1)) (vec ^doubles (:mix i2))))
    (is (= (:loss i1) (:loss i2))))
  (testing "enabled apical path starts empty and derives the next cue from prev"
    (let [spec {:vocab 6 :seed 61 :apical-input-size 6 :apical-source :prev-symbol}
          h0a (hybrid/make-hybrid spec)
          h0b (hybrid/make-hybrid spec)
          [h1 i1] (hybrid/step-token h0a nil [] 1 true)
          [h1b _] (hybrid/step-token h0b nil [] 1 true)]
      (is (= [] (vec (get-in h1 [:tm :prev-apical-input]))))
      (is (= [] (:apical-input i1)))
      (let [syms (:symbols h1)
            want (vec (sort (distinct (map #(mod (long %) 6) (vec (nth syms 1))))))
            [h2 i2] (hybrid/step-token h1 1 [1] 2 true)
            [h3 i3] (hybrid/step-token h1b 1 [1] 3 true)]
        (is (seq (:apical-input i2)))
        (is (= want (:apical-input i2)))
        (is (= (vec (get-in h2 [:tm :prev-apical-input])) want))
        (is (= (:apical-input i2) (:apical-input i3))
            "changing the current token does not change the apical cue used")
        (is (= (vec (get-in h2 [:tm :prev-apical-input]))
               (vec (get-in h3 [:tm :prev-apical-input]))))))))

(deftest apical-options-validate-and-context-source-uses-only-past
  (is (thrown? Exception (hybrid/make-hybrid {:vocab 6 :apical-input-size -1})))
  (is (thrown? Exception (hybrid/make-hybrid {:vocab 6 :apical-input-size 8
                                              :apical-source :bogus})))
  (let [spec {:vocab 8 :seed 5 :sym-width 5 :apical-input-size 16
              :apical-source :prev-context}
        advance (fn [h0]
                  (reduce (fn [[hh prev ctx] x]
                            (let [[h' _] (hybrid/step-token hh prev ctx x true)]
                              [h' x (conj ctx x)]))
                          [h0 nil []] [0 1]))
        [h1 _] (advance (hybrid/make-hybrid spec))
        [h1b _] (advance (hybrid/make-hybrid spec))
        syms (:symbols h1)
        expected (vec (sort (distinct (map #(mod (long %) 16)
                                           (concat (vec (nth syms 0)) (vec (nth syms 1)))))))
        [_ info-a] (hybrid/step-token h1 1 [0 1] 2 true)
        [_ info-b] (hybrid/step-token h1b 1 [0 1] 3 true)]
    (is (= expected (:apical-input info-a)))
    (is (= expected (:apical-input info-b)))))


(deftest spatial-pooler-default-path-and-optional-wiring
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
              [0 1 2 4 5 3 0 1 2 4 5 3]]
        run (fn [h] (reduce (fn [hh s] (first (hybrid/run-sequence hh s true))) h seqs))
        h1 (run (hybrid/make-hybrid {:vocab 6 :seed 61}))
        h2 (run (hybrid/make-hybrid {:vocab 6 :seed 61 :spatial-pooler nil}))]
    (is (nil? (:spatial-pooler-state h1)))
    (is (= (vec (:mix (second (hybrid/step-token h1 5 [0 1 2 3 4] 0 false))))
           (vec (:mix (second (hybrid/step-token h2 5 [0 1 2 3 4] 0 false)))))
        "nil spatial pooler keeps the default random-SDR path identical")
    (let [sp-opts {:ff-potential-radius 1.0 :ff-init-frac 0.5
                   :activation-level 0.15
                   :proximal {:stimulus-threshold 1 :learn-threshold 1}}
          h0 (hybrid/make-hybrid {:vocab 6 :seed 61 :column-count 32 :sym-width 6
                                  :spatial-pooler sp-opts})
          [h3 sc3] (hybrid/run-sequence h0 [0 1 2 3 4 5 0 1 2 3 4 5] true)
          [h4 info] (hybrid/step-token h3 5 [0 1 2 3 4] 0 true)]
      (is (seq (:spatial-columns info)))
      (is (every? #(<= 0 (long %) 31) (:spatial-columns info)))
      (is (> (:timestep (:spatial-pooler-state h4)) 0))
      (is (number? (:hybrid-loss sc3)))
      (is (thrown? Exception
                   (hybrid/make-hybrid {:vocab 6 :spatial-pooler
                                        {:column-dimensions [99] :input-size 128}})))
      (is (thrown? Exception
                   (hybrid/make-hybrid {:vocab 6 :spatial-pooler {:input-size 10}}))))))


(deftest spatial-pooler-wired-hybrid-learns-a-short-sequence
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
              [0 1 2 4 5 3 0 1 2 4 5 3]]
        opts {:vocab 6 :seed 61 :column-count 64 :sym-width 12
              :spatial-pooler {:ff-potential-radius 1.0 :ff-init-frac 0.5
                               :activation-level 0.2
                               :proximal {:stimulus-threshold 1 :learn-threshold 1}}}
        h0 (hybrid/make-hybrid opts)
        ev0 (hybrid/evaluate h0 seqs)
        h (hybrid/train h0 seqs 8)
        ev1 (hybrid/evaluate h seqs)]
    (is (pos? (long (:timestep (:spatial-pooler-state h)))))
    (is (< (double (:hybrid-loss ev1)) 1.1)
        (str "trained SP-wired hybrid loss " (:hybrid-loss ev1)
             " vs fresh " (:hybrid-loss ev0)))
    (is (< (double (:tm-loss ev1)) 1.1)
        (str "trained SP-wired TM loss " (:tm-loss ev1)))
    (is (>= (double (:accuracy ev1)) 0.7)
        (str "SP-wired hybrid accuracy " (:accuracy ev1)))))

(deftest stale-hybrid-handle-fails-fast
  (let [h (hybrid/make-hybrid {:vocab 6 :seed 61})
        [h1 _] (hybrid/step-token h nil [] 0 true)]
    (is (thrown-with-msg? Exception #"stale TM handle"
                          (hybrid/step-token h 0 [] 1 true))
        "reusing the old hybrid after a learning step throws instead of hanging")
    (is (some? (hybrid/step-token h1 0 [] 1 true))
        "the returned hybrid continues learning")))

(deftest burst-rate-aligns-with-current-token
  (testing "token 0 reports its own post-compute burst, not the prior zero burst"
    (let [h0 (hybrid/make-hybrid {:vocab 6 :seed 61})
          pre0 (metrics/burst-rate (:tm h0))
          [h1 info] (hybrid/step-token h0 nil [] 0 true)
          post1 (metrics/burst-rate (:tm h1))]
      (is (= 0.0 pre0))
      (is (> post1 0.0))
      (is (= post1 (:burst-rate info)))
      (is (= 1.0 (:burst-rate info)))))
  (testing "changing burst patterns align per token and replay deterministically"
    (let [train-seq [0 1 2 3 4 5 0 1 2 3 4 5]
          replay [0 1 2 4 5 3 0 1 4 5 2 3]
          run (fn []
                (let [trained (hybrid/train (hybrid/make-hybrid {:vocab 6 :seed 61})
                                            [train-seq] 20)]
                  (loop [h (assoc trained :tm (tm/reset (:tm trained)))
                         prev nil ctx [] i 0 rows []]
                    (if (< i (count replay))
                      (let [x (long (nth replay i))
                            pre (metrics/burst-rate (:tm h))
                            [h' info] (hybrid/step-token h prev ctx x false)
                            post (metrics/burst-rate (:tm h'))]
                        (recur h' x (conj ctx x) (inc i)
                               (conj rows {:x x :pre pre :post post
                                           :info (:burst-rate info)
                                           :loss (:loss info)})))
                      rows))))
          r1 (run)
          r2 (run)
          bursts (mapv :info r1)]
      (doseq [{:keys [x pre post info]} r1]
        (is (= post info)
            (str "token " x " reported burst " info " but post TM burst is " post)))
      (is (> (count (distinct bursts)) 1)
          (str "replay should exercise a changing burst pattern: " bursts))
      (is (some (fn [{:keys [pre post]}] (not= pre post)) r1))
      (is (= bursts (mapv :info r2)) "same seed yields the same burst alignment")
      (is (= (mapv :loss r1) (mapv :loss r2)) "same seed yields identical losses"))))

(deftest delta-forecast-handles-scalar-temp-hint
  (let [h0 (hybrid/make-hybrid {:vocab 4 :seed 61 :temp 2.5})
        h (hybrid/train h0 [[0 1 2 3 0 1 2 3] [0 1 2 3 0 1 2 3]] 6)
        forecast (var-get #'holon.model.hybrid/delta-forecast)
        ^doubles p (forecast h 2)]
    (is (= 4 (alength p)))
    (is (< (Math/abs (- 1.0 (reduce + (vec p)))) 1e-9))
    (is (every? #(and (>= (double %) 0.0) (<= (double %) 1.0)) (vec p)))))
