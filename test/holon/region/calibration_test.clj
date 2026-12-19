(ns holon.region.calibration-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.region.calibration :as cal]
            [holon.region.decision :as decision]
            [holon.region.state :as st]
            [holon.region.checkpoint :as cp]
            [holon.rng :as rng]
            [holon.bench.s1c-c0-calibration :as bench-cal]))

(defn- approx= [a b] (< (Math/abs (- (double a) (double b))) 1e-9))
(defn- approx1 [a b] (< (Math/abs (- (double a) (double b))) 1e-6))
(defn- approx4 [a b] (< (Math/abs (- (double a) (double b))) 1e-4))

(defn- ref-bootstrap [diffs seed reps]
  (let [diffs (vec (map double diffs))
        n (count diffs)
        r (rng/make-rng (long seed))
        means (vec (for [_ (range reps)]
                     (let [sum (loop [j 0 s 0.0]
                                 (if (< j n)
                                   (let [idx (mod (bit-and (rng/next-long! r) 0x7fffffff) n)]
                                     (recur (inc j) (+ s (double (nth diffs idx)))))
                                   s))]
                       (/ sum (double n)))))
        sorted (vec (sort means))
        li (long (Math/floor (* 0.025 (double (dec (count sorted))))))
        ui (long (Math/floor (* 0.975 (double (dec (count sorted))))))]
    {:lower (double (nth sorted li))
     :upper (double (nth sorted ui))
     :mean (/ (reduce + 0.0 means) (double reps))
     :reps (long reps)}))

(deftest metrics-and-schema-helpers-exact
  (is (< (Math/abs (- (cal/log-score 0.5 1) (Math/log 0.5))) 1e-12))
  (is (< (Math/abs (- (cal/log-score 0.5 0) (Math/log 0.5))) 1e-12))
  (is (< (Math/abs (- (cal/log-score 0.0 1) (Math/log 1e-15))) 1e-12))
  (is (< (Math/abs (- (cal/log-score 1.0 0) (Math/log (- 1.0 (- 1.0 cal/eps))))) 1e-12))
  (is (< (Math/abs (- (cal/brier-score 0.8 1) 0.04)) 1e-12))
  (is (< (Math/abs (- (cal/brier-score 0.3 0) 0.09)) 1e-12))
  (is (= 0.0 (cal/ece10 [] [])))
  (is (= 0.0 (cal/ece10 [0.0 1.0] [0 1])))
  (is (< (Math/abs (- (cal/ece10 [0.5 0.5] [0 1]) 0.5)) 1e-12))
  (is (< (Math/abs (- (cal/ece10 [0.1 0.9] [1 1]) 0.5)) 1e-12))
  (is (< (Math/abs (- (cal/ece10 [0.5 0.5 0.9] [0 1 1]) (/ 1.1 3.0))) 1e-12))
  (is (= 0 (cal/pit-bin 0.0)))
  (is (= 0 (cal/pit-bin 0.099999)))
  (is (= 1 (cal/pit-bin 0.1)))
  (is (= 9 (cal/pit-bin 0.999999)))
  (is (= 9 (cal/pit-bin 1.0)))
  (is (= 0.25 (cal/pit-midrank 0.2 0.1)))
  (is (= [0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0]
         (vec (cal/pit-bin-masses []))))
  (is (= [0.2 0.4 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.4]
         (vec (cal/pit-bin-masses [0.05 0.15 0.15 0.95 1.0]))))
  (is (= 249 (cal/percentile-index 0.025 10000)))
  (is (= 9749 (cal/percentile-index 0.975 10000)))
  (testing "paired bootstrap frozen SplitMix64 algorithm"
    (let [diffs [0.1 0.2 0.3 -0.05]
          got (cal/paired-bootstrap diffs 20261217 200)
          exp (ref-bootstrap diffs 20261217 200)]
      (is (= 200 (:reps got)))
      (is (< (Math/abs (- (:lower got) (:lower exp))) 1e-12))
      (is (< (Math/abs (- (:upper got) (:upper exp))) 1e-12))
      (is (< (Math/abs (- (:mean got) (:mean exp))) 1e-12)))
    (is (= 10000 (:reps (cal/paired-bootstrap [0.1 0.2 0.3])))))
  (testing "Beta helpers"
    (is (= 0.5 (cal/beta-predict [0 0] 50)))
    (is (= 0.5 (cal/beta-predict [49 0] 50)))
    (is (false? (cal/beta-calibrated? [49 0] 50)))
    (is (true? (cal/beta-calibrated? [49 1] 50)))
    (is (< (Math/abs (- (cal/beta-predict [49 1] 50) (/ 50.0 52.0))) 1e-12))
    (is (= [1 0] (cal/beta-update [0 0] 1)))
    (is (= [0 1] (cal/beta-update [0 0] 0)))
    (is (= 50 cal/min-samples))
    (is (= 500 cal/cal-window))
    (is (= 10 cal/cal-bins))
    (is (= 100 cal/tail-min-samples))
    (is (= 100 cal/readout-min-samples))
    (is (= 50.0 cal/interval-exposure))
    (is (= 16 cal/interval-K)))
  (testing "CalibratedSignal precision_norm clamp and defaults"
    (let [s (cal/signal {:id :s :source-kind :region :channel-id :c :source-id :r
                         :kind :binary :precision-norm 2.5 :calibrated? false
                         :n-samples 0})]
      (is (= 1.0 (:precision-norm s)))
      (is (= 0 (:n-samples s)))
      (is (= {:flag :stable :probability 1.0} (:regime s)))
      (is (= 0.0 (:precision-norm (cal/signal {:precision-norm -1})))))))

(deftest predicted-cold-start-backoff-and-frozen-design
  (let [c0 (cal/make-predicted-calibrator {:channel-id :a})
        p0 (cal/predicted-predict c0 {:context 0 :channel-id :a :p-raw 0.2})
        ctx-not-yet (reduce (fn [c _] (cal/predicted-update c {:context 0 :channel-id :a :p-raw 0.2} 1))
                            c0 (range 49))
        p49 (cal/predicted-predict ctx-not-yet {:context 0 :channel-id :a :p-raw 0.2})
        ctx50 (cal/predicted-update ctx-not-yet {:context 0 :channel-id :a :p-raw 0.2} 1)
        p50-ctx (cal/predicted-predict ctx50 {:context 0 :channel-id :a :p-raw 0.2})
        p50-ch (cal/predicted-predict ctx50 {:context 1 :channel-id :a :p-raw 0.2})
        p50-glob (cal/predicted-predict ctx50 {:context 1 :channel-id :b :p-raw 0.2})
        p50-none (cal/predicted-predict ctx50 {:context 1 :channel-id :c :p-raw 0.8})]
    (is (= 2 (:bin p0)))
    (is (false? (:calibrated? p0)))
    (is (true? (:abstain? p0)))
    (is (= 0.5 (:p p0)))
    (is (= :none (:scope p0)))
    (is (= 0.5 (:p p49)))
    (is (true? (:abstain? p49)))
    (is (false? (:calibrated? p49)))
    (is (true? (:calibrated? p50-ctx)))
    (is (= :context (:scope p50-ctx)))
    (is (< (Math/abs (- (:p p50-ctx) (/ 51.0 52.0))) 1e-12))
    (is (true? (:calibrated? p50-ch)))
    (is (= :channel (:scope p50-ch)))
    (is (< (Math/abs (- (:p p50-ch) (/ 51.0 52.0))) 1e-12))
    (is (true? (:calibrated? p50-glob)))
    (is (= :global (:scope p50-glob)))
    (is (< (Math/abs (- (:p p50-glob) (/ 51.0 52.0))) 1e-12))
    (is (= :none (:scope p50-none)))
    (is (true? (:abstain? p50-none)))
    (is (= 50 (get-in ctx50 [:global 2 0])))
    (is (= [50 0] (get-in ctx50 [:ctx [0 2]])))
    (is (= [50 0] (get-in ctx50 [:channel [:a 2]])))
    (is (nil? (get-in ctx50 [:global 8])))
    (is (= [50 0] (get-in ctx50 [:global 2])))
    (is (= c0 (cal/make-predicted-calibrator {:channel-id :a})))
    (let [d (bench-cal/predicted-all)
          rows (:rows d)
          boot (:bootstrap d)
          exp-ece [0.015905380862790038 0.011840186971845178 0.019480086326986508]
          exp-log [-0.5952967211240541 -0.5888498139300204 -0.5946942535395903]]
      (doseq [[r e l] (map vector rows exp-ece exp-log)]
        (is (<= (double (:ece r)) 0.05))
        (is (< (double (:ece r)) (double (:raw-ece r))))
        (is (< (Math/abs (- (double (:ece r)) e)) 1e-9))
        (is (< (Math/abs (- (double (:log-score r)) l)) 1e-9))
        (is (= 600 (:availability-misses r)))
        (is (= 500 (:cold-start-abstentions r)))
        (is (= 11400 (:n r)))
        (is (pos? (double (:dlog-raw r))))
        (is (pos? (double (:dlog-context r))))
        (is (pos? (double (:dlog-marginal r))))
        (is (pos? (double (:dbrier-raw r))))
        (is (pos? (double (:dbrier-context r))))
        (is (pos? (double (:dbrier-marginal r)))))
      (is (< (Math/abs (- (get-in boot [:log-raw :lower]) 0.068941)) 1e-6))
      (is (< (Math/abs (- (get-in boot [:log-context :lower]) 0.006394)) 1e-6))
      (is (< (Math/abs (- (get-in boot [:log-marginal :lower]) 0.097464)) 1e-6))
      (is (< (Math/abs (- (get-in boot [:brier-raw :lower]) 0.015043)) 1e-6))
      (is (< (Math/abs (- (get-in boot [:brier-context :lower]) 0.002785)) 1e-6))
      (is (< (Math/abs (- (get-in boot [:brier-marginal :lower]) 0.045576)) 1e-6))
      (doseq [[k v] boot]
        (is (pos? (double (:lower v))) (str "bootstrap lower " k))
        (is (<= (double (:lower v)) (double (:upper v))) (str "bootstrap order " k))))))

(deftest burst-fixed-edges-cold-start-and-frozen-design
  (let [xs (mapv (fn [t] (- (* 6.0 (/ (double (mod (dec t) 600)) 599.0)) 3.0))
                 (range 1 501))
        edges (cal/quantile-edges xs)
        sv (vec (sort xs))
        exp-edges (mapv #(nth sv (quot (* (long %) 500) 10)) (range 1 10))
        quoted [-2.499164942 -1.998329884 -1.497494825 -0.996659767 -0.495824708
                0.005010351 0.505845409 1.006680468 1.507515526]]
    (is (= exp-edges edges))
    (doseq [[e q] (map vector edges quoted)]
      (is (< (Math/abs (- (double e) (double q))) 1e-5)))
    (is (= 0 (cal/bin-with-edges [1.0 2.0] 0.999)))
    (is (= 1 (cal/bin-with-edges [1.0 2.0] 1.0)))
    (is (= 1 (cal/bin-with-edges [1.0 2.0] 1.5)))
    (is (= 2 (cal/bin-with-edges [1.0 2.0] 2.0)))
    (testing "warmup first49 cold-start abstain; fixed rolling500 window"
      (let [ys (mapv #(mod % 2) (range 1 1202))
            init (cal/make-burst-calibrator)
            res (loop [t 1 cal0 init results []]
                  (if (> t 1201)
                    results
                    (let [x (- (* 6.0 (/ (double (mod (dec t) 600)) 599.0)) 3.0)
                          y (nth ys (dec t))
                          [cal1 pred] (cal/burst-step cal0 x y)]
                      (recur (inc t) cal1 (conj results [t cal1 pred])))))
            cal499 (second (nth res 498))
            [cal500 pred500] (let [r (nth res 499)]
                               [(second r) (nth r 2)])
            [cal501 pred501] (let [r (nth res 500)]
                               [(second r) (nth r 2)])]
        (doseq [t (range 1 50)]
          (let [pred (nth (nth res (dec t)) 2)]
            (is (true? (:abstain? pred)) (str "cold start t " t))
            (is (false? (:calibrated? pred)))
            (is (= 0.5 (:p pred)))))
        (is (= :warmup (:phase (nth (nth res 49) 1))))
        (is (= 499 (count (:samples cal499))))
        (is (= [] (:samples cal500)))
        (is (= 500 (count (:ring cal500))))
        (is (seq edges))
        (is (= :active (:phase cal500)))
        (is (true? (:calibrated? pred501)))
        (is (false? (:abstain? pred501)))
        (is (= (cal/bin-with-edges edges
                                   (- (* 6.0 (/ 500.0 599.0)) 3.0))
               (:bin pred501)))
        (is (= 500 (reduce + (map (fn [[s f]] (+ s f)) (:counts cal500)))))
        (is (= 500 (reduce + (map (fn [[s f]] (+ s f)) (:counts cal501)))))
        (is (= 1 (mod (:pos cal501) 500))))))
  (let [b (bench-cal/burst-all)
        rows (:rows b)
        exp-ece [0.018968157999358904 0.012968344726525059 0.01841480934868776]]
    (doseq [[r e] (map vector rows exp-ece)]
      (is (<= (double (:ece r)) 0.05))
      (is (< (Math/abs (- (double (:ece r)) (double e))) 1e-9))
      (is (= 0 (:abstentions r)))
      (is (= 11500 (:n r)))
      (is (pos? (double (:dlog r))))
      (is (pos? (double (:dbrier r)))))
    (is (< (Math/abs (- (double (:lower (:log-bootstrap b))) 0.248775)) 1e-6))
    (is (< (Math/abs (- (double (:lower (:brier-bootstrap b))) 0.108671)) 1e-6))
    (doseq [r rows]
      (is (every? number? (:edges r)))
      (is (= 9 (count (:edges r)))))))

(deftest anomaly-adaptive-tail-cold-start-and-frozen-design
  (let [a0 (cal/make-anomaly-calibrator)
        p0 (cal/anomaly-predict a0 0.0)]
    (is (false? (:calibrated? p0)))
    (is (true? (:abstain? p0)))
    (is (nil? (:p-tail p0)))
    (is (nil? (:anomaly-log-likelihood p0)))
    (is (nil? (:anomaly-score p0)))
    (is (= 0 (:n-history p0)))
    (testing "first100 events abstain; t101 exact adaptive denominator"
      (let [a100 (reduce (fn [a _] (cal/anomaly-observe a 0.0)) a0 (range 100))
            p100 (cal/anomaly-predict a100 0.0)
            p-hi (cal/anomaly-predict a100 2.0)
            p-low (cal/anomaly-predict a100 -1.0)]
        (doseq [t (range 100)]
          (let [a (reduce (fn [a _] (cal/anomaly-observe a 0.0)) a0 (range t))]
            (is (true? (:abstain? (cal/anomaly-predict a 0.0)))
                (str "abstain history " t))))
        (is (true? (:calibrated? p100)))
        (is (= 100 (:n-history p100)))
        (is (< (Math/abs (- (:p-tail p100) (/ 101.0 102.0))) 1e-12))
        (is (< (Math/abs (- (:anomaly-log-likelihood p100) (Math/log (/ 101.0 102.0)))) 1e-12))
        (is (< (Math/abs (- (:anomaly-score p100) (- (Math/log (/ 101.0 102.0))))) 1e-12))
        (is (= (:p-tail p100) (:anomaly-pvalue p100)))
        (is (= (Math/log (:p-tail p100)) (:anomaly-log-likelihood p100)))
        (is (= (- (:anomaly-log-likelihood p100)) (:anomaly-score p100)))
        (is (< (Math/abs (- (:p-tail p-hi) (/ 1.0 102.0))) 1e-12))
        (is (< (Math/abs (- (:p-tail p-low) (/ 101.0 102.0))) 1e-12))
        (doseq [[alpha pred] [[0.05 p-hi] [0.05 p-low] [0.01 p-hi] [0.10 p-low]]]
          (is (= (<= (double (:p-tail pred)) alpha)
                 (>= (double (:anomaly-score pred)) (- (Math/log alpha))))
              (str "threshold equivalence alpha " alpha)))))
    (testing "rolling500 window denominator and eviction"
      (let [a600 (reduce (fn [a _] (cal/anomaly-observe a 0.0)) a0 (range 600))
            p1 (cal/anomaly-predict a600 1.0)
            p0 (cal/anomaly-predict a600 0.0)]
        (is (= 600 (:n-history p1)))
        (is (= 500 (count (:recent a600))))
        (is (= 500 (count (:sorted a600))))
        (is (< (Math/abs (- (:p-tail p1) (/ 1.0 502.0))) 1e-12))
        (is (< (Math/abs (- (:p-tail p0) (/ 501.0 502.0))) 1e-12)))))
  (let [rows (:rows (bench-cal/anomaly-all))
        exp-fpr {507 {0.01 0.01000 0.05 0.04956 0.10 0.09986}
                 508 {0.01 0.00987 0.05 0.04988 0.10 0.09959}
                 509 {0.01 0.00986 0.05 0.04984 0.10 0.099099}}
        exp-det {507 0.904 508 0.922 509 0.906}]
    (is (= 3 (count rows)))
    (doseq [r rows]
      (let [seed (:seed r)]
        (is (= 100 (:abstentions r)))
        (is (= 99900 (:n-null r)))
        (is (= (exp-det seed) (:detection r)))
        (doseq [[a f] (:fpr r)]
          (is (<= (Math/abs (- (double f) (double a))) 0.02))
          (is (< (Math/abs (- (double f) (double (get-in exp-fpr [seed a])))) 1e-4)
              (str "seed " seed " alpha " a)))
        (let [ff (:first-fields r)]
          (is (= #{:p-tail :anomaly-log-likelihood :anomaly-score}
                 (set (keys ff))))
          (is (< (Math/abs (- (:anomaly-log-likelihood ff)
                              (Math/log (:p-tail ff)))) 1e-12))
          (is (< (Math/abs (- (:anomaly-score ff)
                              (- (:anomaly-log-likelihood ff)))) 1e-12))
          (is (<= (:anomaly-log-likelihood ff) 0.0)))))))

(deftest readout-dirichlet-temperature-cold-start-and-frozen-design
  (is (= 51 (count cal/readout-grid)))
  (doseq [[i T] (map-indexed vector cal/readout-grid)]
    (is (< (Math/abs (- (double T) (+ 0.5 (* 0.05 (double i))))) 1e-12)))
  (is (= 2.5 (nth cal/readout-grid 40)))
  (is (= 1.0 (cal/readout-fit-T [])))
  (is (= 0.5 (cal/readout-fit-T [[[0.5 0.5] 0]])))
  (testing "cold-start prior-smoothed/uniform and active pooling exact"
    (let [r0 (cal/make-readout-calibrator {:K 3})
          p0 (cal/readout-predict r0 {:context 0 :raw [0.6 0.2 0.2]})]
      (is (false? (:calibrated? p0)))
      (is (true? (:abstain? p0)))
      (is (= :none (:scope p0)))
      (is (= 1.0 (:T p0)))
      (is (every? #(< (Math/abs (- % (/ 1.0 3.0))) 1e-12) (:p-cal p0)))
      (let [r100 (reduce (fn [r _] (cal/readout-observe r {:context 0 :raw [0.6 0.2 0.2] :outcome 0}))
                         r0 (range 100))
            pred (cal/readout-predict r100 {:context 0 :raw [0.6 0.2 0.2]})
            q [(/ 101.0 103.0) (/ 1.0 103.0) (/ 1.0 103.0)]
            pT (cal/temp-dist [0.6 0.2 0.2] 1.0)
            pool (mapv * q pT)
            tot (reduce + 0.0 pool)
            exp (mapv #(/ (double %) tot) pool)]
        (is (true? (:calibrated? pred)))
        (is (false? (:abstain? pred)))
        (is (= :context (:scope pred)))
        (doseq [[got e] (map vector (:p-cal pred) exp)]
          (is (< (Math/abs (- got e)) 1e-12)))
        (doseq [[got e] (map vector (:p-t pred) [0.6 0.2 0.2])]
          (is (< (Math/abs (- got e)) 1e-12)))))
    (testing "log-linear pooling with fitted temperature T=2 exact"
      (let [r (cal/make-readout-calibrator {:K 3})
            r (assoc r :T 2.0
                     :ctx {0 {:counts [20 30 50] :total 100}})
            pred (cal/readout-predict r {:context 0 :raw [0.5 0.3 0.2]})
            q [(/ 21.0 103.0) (/ 31.0 103.0) (/ 51.0 103.0)]
            raw [0.5 0.3 0.2]
            logs (mapv (fn [qi ri] (+ (Math/log qi) (/ (Math/log ri) 2.0))) q raw)
            m (reduce max logs)
            ex (mapv #(Math/exp (- (double %) m)) logs)
            tot (reduce + 0.0 ex)
            exp (mapv #(/ (double %) tot) ex)]
        (is (= :context (:scope pred)))
        (is (= 2.0 (:T pred)))
        (doseq [[got e] (map vector (:p-cal pred) exp)]
          (is (< (Math/abs (- got e)) 1e-12))))))
  (testing "backoff context -> channel -> global"
    (let [r (cal/make-readout-calibrator {:K 3})
          rc (assoc r :channel {:counts [50 30 20] :total 100}
                    :global {:counts [0 0 0] :total 0})
          pred (cal/readout-predict rc {:context 0 :raw [0.6 0.2 0.2]})]
      (is (true? (:calibrated? pred)))
      (is (= :channel (:scope pred)))
      (is (seq (:p-cal pred)))))
  (testing "credible-set randomized boundary rule and class-index tie order"
    (is (= #{0 1} (cal/credible-set-members [0.5 0.3 0.2] 0.6 0.0)))
    (is (= #{0} (cal/credible-set-members [0.5 0.3 0.2] 0.6 0.5)))
    (is (= #{0 1 2} (cal/credible-set-members [0.5 0.3 0.2] 0.95 0.5)))
    (is (= #{0 1} (cal/credible-set-members [0.5 0.3 0.2] 0.95 0.9)))
    (is (= #{0 1 2} (cal/credible-set-members [0.5 0.3 0.2] 1.0 0.999)))
    (is (= #{0 1} (cal/credible-set-members [0.5 0.5 0.0] 0.6 0.1)))
    (is (= #{0} (cal/credible-set-members [0.5 0.5 0.0] 0.6 0.3))))
  (let [d (bench-cal/readout-all)
        rows (:rows d)
        exp-flat [0.011978577822800575 0.015204251565880837 0.007892296369299967]
        exp-top [0.0241006160772223 0.029542943277410003 0.035600008005299985]
        exp-cov [{0.5 0.5023 0.8 0.7921 0.9 0.8971 0.95 0.9482}
                 {0.5 0.4926 0.8 0.7859 0.9 0.8935 0.95 0.9458}
                 {0.5 0.4808 0.8 0.7772 0.9 0.8881 0.95 0.9430}]
        ks [3 5 8]]
    (doseq [[r ef et ec k] (map vector rows exp-flat exp-top exp-cov ks)]
      (is (= k (:K r)))
      (is (<= (double (:ece-flat r)) 0.05))
      (is (<= (double (:ece-top r)) 0.05))
      (is (< (Math/abs (- (double (:ece-flat r)) ef)) 1e-9))
      (is (< (Math/abs (- (double (:ece-top r)) et)) 1e-9))
      (is (= 100 (:abstentions r)))
      (is (= 11500 (:n r)))
      (doseq [c [0.5 0.8 0.9 0.95]]
        (let [v (double (get (:coverage r) c))]
          (is (<= (Math/abs (- v c)) 0.05))
          (is (< (Math/abs (- v (double (get ec c)))) 1e-4) (str "coverage " c)))))
    (is (< (Math/abs (- (double (:lower (:uniform-bootstrap d))) 0.081028)) 1e-6))
    (is (< (Math/abs (- (double (:lower (:raw-bootstrap d))) 0.233358)) 1e-6))))

(deftest interval-pit-precision-exposure-exact
  (testing "Negative Binomial predictive CDF/PMF at exposure50"
    (is (< (Math/abs (- (cal/nb-pmf 0 50.0) (/ 1.0 51.0))) 1e-12))
    (is (< (Math/abs (- (cal/nb-cdf 0 50.0) (/ 1.0 51.0))) 1e-12))
    (is (< (Math/abs (- (cal/nb-cdf 1 50.0)
                        (- 1.0 (Math/pow (/ 50.0 51.0) 2.0)))) 1e-12))
    (is (= 0.0 (cal/nb-cdf -1 50.0)))
    (is (= [14 70] (cal/central-discrete-interval 0.5 50.0)))
    (is (= [5 116] (cal/central-discrete-interval 0.8 50.0)))
    (is (= [2 151] (cal/central-discrete-interval 0.9 50.0)))
    (is (= [1 186] (cal/central-discrete-interval 0.95 50.0)))
    (is (< (Math/abs (- (cal/pit-midrank-nb 0 50.0) (/ 1.0 102.0))) 1e-12))
    (let [pit1 (cal/pit-midrank-nb 1 50.0)
          exp (+ (/ 1.0 51.0) (* 0.5 (/ 1.0 51.0) (/ 50.0 51.0)))]
      (is (< (Math/abs (- pit1 exp)) 1e-12))))
  (testing "precision_norm over declared K=16 count support bins"
    (let [Q (cal/count-support-probabilities 50.0)]
      (is (= 16 (count Q)))
      (is (< (Math/abs (- (reduce + 0.0 Q) 1.0)) 1e-12))
      (is (< (Math/abs (- (cal/precision-norm Q 16) 0.543794419327)) 1e-9)))
    (is (< (Math/abs (- (cal/precision-norm (assoc (vec (repeat 16 0.0)) 0 1.0) 16) 1.0)) 1e-12))
    (let [u (vec (repeat 16 (/ 1.0 16.0)))
          p (cal/precision-norm u 16)]
      (is (<= 0.0 p 1e-12)))
    (is (= 0.0 (cal/precision-norm [0.5 0.5] 2)))
    (is (= 1.0 (cal/precision-norm [1.0] 1)))
    (is (= 1.0 (cal/precision-norm [1.0 0.0] 2))))
  (let [rows (:rows (bench-cal/interval-all))
        exp-pit [[0.0894 0.1052 0.1089 0.1008 0.0983 0.1015 0.0988 0.0957 0.1010 0.1005]
                 [0.0902 0.1001 0.1072 0.1048 0.0979 0.0963 0.1067 0.0935 0.1031 0.1003]
                 [0.0894 0.1038 0.1025 0.1042 0.0994 0.0984 0.1020 0.0983 0.1009 0.1011]]
        ranges {0.5 [0.5075 0.5164] 0.8 [0.8110 0.8124]
                0.9 [0.9134 0.9138] 0.95 [0.9557 0.9564]}]
    (doseq [[r ep] (map vector rows exp-pit)]
      (is (= 12000 (:n r)))
      (is (< (Math/abs (- (double (:precision-norm r)) 0.543794419327)) 1e-9))
      (is (every? number? (:pit-bins r)))
      (is (= 10 (count (:pit-bins r))))
      (is (< (Math/abs (- (reduce + 0.0 (:pit-bins r)) 1.0)) 1e-12))
      (doseq [[got e] (map vector (:pit-bins r) ep)]
        (is (<= 0.05 (double got) 0.15))
        (is (< (Math/abs (- (double got) (double e))) 1e-4)))
      (doseq [[c v] (:coverage r)]
        (is (<= (Math/abs (- (double v) (double c))) 0.05))
        (let [[lo hi] (get ranges c)]
          (is (<= (- (double lo) 1e-4) (double v) (+ (double hi) 1e-4))
              (str "seed " (:seed r) " coverage " c " = " v)))))))

(deftest cusum-exact-event-and-rng-checkpoint
  (testing "direct frozen residual path alarms at event2504 delay4"
    (let [resid (fn [t] (cond (<= t 2500) (if (odd? t) 0.4 -0.4)
                              (<= t 2510) 2.0
                              :else 0.0))
          res (loop [t 1 st (cal/make-cusum) first-alarm nil false-alarms 0 log []]
                (if (> t 5000)
                  {:st st :first first-alarm :false false-alarms :log (vec log)}
                  (let [st' (cal/cusum-step st (resid t))
                        alarm? (and (some? (:last-alarm st'))
                                    (not= (:last-alarm st') (:last-alarm st)))
                        fa (if (and alarm? (< t 2500)) (inc false-alarms) false-alarms)]
                    (recur (inc t) st'
                           (or first-alarm (when alarm? t))
                           fa
                           (if (and (>= t 2500) (<= t 2504)) (conj log [t st']) log)))))]
      (is (= 2504 (:first res)))
      (is (= 4 (- (:first res) 2500)))
      (is (= 0 (:false res)))
      (is (= 5000 (:n (:st res))))
      (is (= [{:event 2504 :side :positive :kind :positive}
              {:event 2508 :side :positive :kind :positive}]
             (vec (:alarms (:st res)))))
      (is (nil? (:last-alarm (:st res))))
      (is (= [[2500 0.0 0.0] [2501 1.5 0.0] [2502 3.0 0.0]
              [2503 4.5 0.0] [2504 0.0 0.0]]
             (mapv (fn [[t2 st]] [t2 (:cp st) (:cn st)]) (:log res))))))
  (testing "alarm resets only the alarmed side"
    (let [st (cal/cusum-step {:cp 4.9 :cn 2.0 :n 0 :alarms []} 1.0)]
      (is (= 0.0 (:cp st)))
      (is (< (Math/abs (- (:cn st) 0.5)) 1e-12))
      (is (= :positive (:last-alarm st))))
    (let [st (cal/cusum-step {:cp 2.0 :cn 4.9 :n 0 :alarms []} -1.0)]
      (is (< (Math/abs (- (:cp st) 0.5)) 1e-12))
      (is (= 0.0 (:cn st)))
      (is (= :negative (:last-alarm st)))))
  (testing "all seeds same frozen alarm/delay/no false alarms"
    (doseq [r (:rows (bench-cal/cusum-all))]
      (is (= 2504 (:first-alarm r)))
      (is (= 4 (:delay r)))
      (is (= 0 (:false-alarms r)))))
  (testing "named RNG stream state checkpoint/restore unchanged continuation"
    (let [r (rng/make-rng 516)
          _ (rng/next-long! r)
          s0 (-> (st/make-state {:seed 516})
                 (assoc-in [:rng-registry :calibration :state] r))
          r1 (cp/roundtrip s0)
          restored-rng (get-in r1 [:rng-registry :calibration :state])
          l-orig (rng/next-long! r)
          l-rest (rng/next-long! restored-rng)]
      (is (= l-orig l-rest))
      (is (cp/exact-restore? s0 r1))
      (is (= (cp/encode (cp/checkpoint s0))
             (cp/encode (cp/checkpoint r1)))))))

(deftest cold-start-abstain-never-blocks-inert-decisions
  (let [p (cal/predicted-predict (cal/make-predicted-calibrator) {:context 0 :p-raw 0.4})
        h (decision/make-head {:option-values [1.0 0.0] :visits 0})
        h1 (decision/inert-advance h 1)]
    (is (true? (:abstain? p)))
    (is (false? (:calibrated? p)))
    (is (= 1 (:visits h1)))
    (is (= [1.0 0.0] (:option-values h1)))
    (is (< (Math/abs (- (:confidence h1) 0.25)) 1e-12))
    (is (= 1 (:last-event h1)))))

(deftest anomaly-observe-ring-array-window-parity
  (let [a0 (cal/make-anomaly-calibrator)
        xs (mapv #(+ 0.0 (double %)) (range 600))
        a600 (reduce cal/anomaly-observe a0 xs)
        recent (vec (:recent a600))
        sorted (vec (:sorted a600))
        pred-hi (cal/anomaly-predict a600 1000.0)
        pred-lo (cal/anomaly-predict a600 -1.0)]
    (is (= 500 (count recent)))
    (is (= (mapv double (range 100 600)) recent))
    (is (= (mapv double (range 100 600)) sorted))
    (is (= 600 (:n-history pred-hi)))
    (is (< (Math/abs (- (:p-tail pred-hi) (/ 1.0 502.0))) 1e-12))
    (is (< (Math/abs (- (:p-tail pred-lo) (/ 501.0 502.0))) 1e-12))
    (testing "duplicates and out-of-order eviction preserve multiset"
      (let [a (reduce cal/anomaly-observe a0 [3.0 1.0 2.0 1.0 4.0 2.0])
            rec (vec (:recent a))
            srt (vec (:sorted a))]
        (is (= [3.0 1.0 2.0 1.0 4.0 2.0] rec))
        (is (= (sort rec) srt))))))
