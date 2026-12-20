(ns holon.memory.gla-csr3-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.memory.gla :as gla]
            [holon.memory.gla.pure :as pure]))

(defn- max-abs-diff [^doubles a ^doubles b]
  (let [n (alength a)]
    (loop [i 0 m 0.0]
      (if (< i n)
        (let [d (Math/abs (- (aget a i) (aget b i)))]
          (recur (inc i) (if (> d m) d m)))
        m))))

(defn- loss-mean [model tokens]
  (let [f (gla/forward model tokens)]
    (/ (double (:loss f)) (double (max 1 (long (:n-pred f)))))))

(defn- grad-max-errors [model tokens]
  (let [fwd (gla/forward model tokens)
        gr (gla/backward model fwd)
        eps 1e-5]
    (into {}
          (for [[k g] gr]
            [k (let [^doubles p (get-in model [:params k])
                     ^doubles ga g
                     n (alength p)]
                 (loop [i 0 m 0.0 mx-g 0.0]
                   (if (< i n)
                     (let [orig (aget p i)
                           _ (aset p i (+ orig eps))
                           lp (loss-mean model tokens)
                           _ (aset p i (- orig eps))
                           lm (loss-mean model tokens)
                           _ (aset p i orig)
                           ana (aget ga i)
                           num (/ (- lp lm) (* 2.0 eps))
                           err (Math/abs (- num ana))
                           tol (+ 1e-7 (* 1e-5 (Math/abs ana)))]
                       (recur (inc i)
                              (if (> err tol) (max m err) m)
                              (max mx-g (Math/abs ana))))
                     [m mx-g])))]))))

(defn- dot-prod ^double [^doubles a ^doubles b ^long n]
  (loop [i 0 acc 0.0]
    (if (< i n)
      (recur (inc i) (+ acc (* (aget a i) (aget b i))))
      acc)))

(defn- softmax-vec [^doubles z]
  (let [n (alength z)
        mx (loop [i 0 m (- (Double/MAX_VALUE))]
             (if (< i n)
               (recur (inc i) (max (double m) (aget z i)))
               m))
        out (double-array n)
        total (loop [i 0 s 0.0]
                (if (< i n)
                  (let [ev (Math/exp (- (aget z i) mx))]
                    (aset out i ev)
                    (recur (inc i) (+ s ev)))
                  s))]
    (dotimes [i n] (aset out i (/ (aget out i) total)))
    out))

(defn- sink-masses
  "Sum of softmax mass on the always-attendable sink slots at each step,
  recomputed from the public forward cache."
  [model fwd]
  (let [W (long (:swa-window model))
        dswa (long (:d-swa model))
        ns (long (or (:swa-sinks model) 0))
        inv (/ 1.0 (Math/sqrt (double dswa)))
        ^doubles b-lag (get-in model [:params :b_lag])
        ^doubles sink-k (get-in model [:params :swa-sink-k])
        cache (:cache fwd)]
    (mapv
     (fn [t]
       (let [nwin (if (>= (inc t) W) W (inc t))
             ^doubles qa (:q-swa (nth cache t))
             raw (double-array (+ nwin ns))]
         (dotimes [lag nwin]
           (let [^doubles ks (:k-swa (nth cache (- t lag)))]
             (aset raw lag (+ (* (dot-prod qa ks dswa) inv)
                              (aget b-lag lag)))))
         (dotimes [s ns]
           (let [off (* s dswa)]
             (aset raw (+ nwin s)
                   (* inv (loop [j 0 acc 0.0]
                            (if (< j dswa)
                              (recur (inc j)
                                     (+ acc (* (aget qa j)
                                               (aget sink-k (+ off j)))))
                              acc))))))
         (let [p (softmax-vec raw)
               mass (loop [s 0 acc 0.0]
                      (if (< s ns)
                        (recur (inc s) (+ acc (aget p (+ nwin s))))
                        acc))]
           mass)))
     (range (count cache)))))

(deftest swa-sink-params-default-off-and-validation
  (let [base {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :seed 7 :conv-kernel 2
              :swa-window 3 :d-swa 2 :d-ff 0}
        m0 (gla/init-model base)
        mz (gla/init-model (assoc base :swa-sinks 0))
        m1 (gla/init-model (assoc base :swa-sinks 1))
        m4 (gla/init-model (assoc base :swa-sinks 4))
        base0 (gla/init-model {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :seed 7
                               :conv-kernel 2 :swa-window 0})]
    (is (not (contains? (:params m0) :swa-sink-k)))
    (is (= (gla/param-count m0) (gla/param-count mz)))
    (is (= (set (keys (:params m0))) (set (keys (:params mz)))))
    (is (zero? (long (:swa-sinks mz))))
    (doseq [k (keys (:params m0))]
      (is (= (vec ^doubles (get (:params m0) k))
             (vec ^doubles (get (:params mz) k)))
          (str "default zero sinks changed param " k)))
    (is (= (vec ^doubles (:probs (peek (:cache (gla/forward m0 [0 1 2 3])))))
           (vec ^doubles (:probs (peek (:cache (gla/forward mz [0 1 2 3])))))))
    (is (= (+ 4 (gla/param-count m0)) (gla/param-count m1)))
    (is (= (+ 16 (gla/param-count m0)) (gla/param-count m4)))
    (is (= (vec ^doubles (get-in m1 [:params :swa-sink-k])) [0.0 0.0]))
    (is (= (vec ^doubles (get-in m1 [:params :swa-sink-v])) [0.0 0.0]))
    (doseq [k (keys (:params m0))]
      (is (= (vec ^doubles (get (:params m0) k))
             (vec ^doubles (get (:params m1) k)))
          (str "enabling sinks shifted existing param " k)))
    (is (= [0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0]
           (vec ^doubles (get-in m4 [:params :swa-sink-k]))))
    (is (thrown? Exception (gla/init-model (assoc base :swa-sinks -1))))
    (is (thrown? Exception (gla/init-model (assoc base :swa-sinks 5))))
    (is (thrown? Exception (gla/init-model (assoc base :swa-sinks 1.5))))
    (is (thrown? Exception (gla/init-model (assoc base0 :swa-sinks 1))))
    (is (= (gla/param-count base0)
           (gla/param-count (gla/init-model (assoc base0 :swa-sinks 0)))))))

(deftest swa-sink-forward-backward-gradients
  (let [spec {:vocab 6 :d-in 4 :d-k 3 :d-v 2 :seed 11 :conv-kernel 3
              :swa-window 3 :d-swa 2 :d-ff 3 :branch-norm true
              :qk-activation :relu :swa-sinks 2}
        model (gla/init-model spec)
        ^doubles sink-k (get-in model [:params :swa-sink-k])
        ^doubles sink-v (get-in model [:params :swa-sink-v])
        _ (doseq [i (range (alength sink-k))]
            (aset sink-k i (* 0.2 (- (double (inc i)) 2.0))))
        _ (doseq [i (range (alength sink-v))]
            (aset sink-v i (* 0.3 (if (even? i) 1.0 -1.0))))
        tokens [1 2 0 4 5]
        f (gla/forward model tokens)
        fp (pure/forward model tokens)]
    (is (< (Math/abs (- (:loss f) (:loss fp))) 1e-12))
    (dotimes [i (count tokens)]
      (is (< (max-abs-diff ^doubles (:probs (nth (:cache f) i))
                           ^doubles (:probs (nth (:cache fp) i)))
             1e-10)
          (str "sink forward native/pure mismatch step " i)))
    (let [g (gla/backward model f)
          gp (pure/backward model fp)]
      (is (= (set (keys g)) (set (keys gp))))
      (doseq [k (keys g)]
        (is (< (max-abs-diff ^doubles (get g k) ^doubles (get gp k)) 1e-10)
            (str "sink native/pure gradient mismatch " k)))
      (let [sk ^doubles (:swa-sink-k g)
            sv ^doubles (:swa-sink-v g)]
        (is (some #(> (Math/abs (aget sk %)) 1e-8) (range (alength sk)))
            "sink key gradients must be active")
        (is (some #(> (Math/abs (aget sv %)) 1e-8) (range (alength sv)))
            "sink value gradients must be active")))
    (let [errors (grad-max-errors model tokens)]
      (doseq [[k [err mx]] errors]
        (is (< err 1e-4) (str "sink finite-diff mismatch " k " err " err))
        (is (> mx 1e-6) (str "sink gradient too small " k " max " mx))))))

(deftest swa-sink-streaming-checkpoint-causality-and-tied
  (let [spec {:vocab 6 :d-in 4 :d-k 3 :d-v 2 :seed 9 :conv-kernel 3
              :d-ff 4 :swa-window 3 :d-swa 2 :branch-norm true
              :qk-activation :sigmoid :swa-sinks 2}
        m (gla/init-model spec)
        ^doubles sink-k (get-in m [:params :swa-sink-k])
        ^doubles sink-v (get-in m [:params :swa-sink-v])
        _ (doseq [i (range (alength sink-k))]
            (aset sink-k i (* 0.15 (- (double i) 1.5))))
        _ (doseq [i (range (alength sink-v))]
            (aset sink-v i (* 0.25 (if (even? i) -1.0 1.0))))
        tokens [1 2 0 4 5 3 2 1]]
    (let [f (gla/forward m tokens)
          fp (pure/forward m tokens)]
      (is (< (Math/abs (- (:loss f) (:loss fp))) 1e-12))
      (dotimes [i (count tokens)]
        (is (< (max-abs-diff ^doubles (:probs (nth (:cache f) i))
                             ^doubles (:probs (nth (:cache fp) i)))
               1e-10))))
    (testing "sinks are always attendable and causal"
      (let [f (gla/forward m tokens)
            masses (sink-masses m f)]
        (is (= (count tokens) (count masses)))
        (doseq [mass masses]
          (is (> mass 0.0) "every step has sink mass"))
        (is (> (double (last masses)) 0.0)
            "sinks stay attendable past the window"))
      (let [m4 (gla/init-model (assoc spec :swa-sinks 0))]
        (is (every? zero? (sink-masses m4 (gla/forward m4 tokens)))))
      (let [a (gla/forward m [1 2 3])
            b (gla/forward m [1 2 3 5 0])
            c (gla/forward m [1 2 3 4 0])]
        (dotimes [i 3]
          (is (< (max-abs-diff ^doubles (:probs (nth (:cache a) i))
                               ^doubles (:probs (nth (:cache b) i)))
                 1e-12))
          (is (< (max-abs-diff ^doubles (:probs (nth (:cache a) i))
                               ^doubles (:probs (nth (:cache c) i)))
                 1e-12))
          (when (< i 2)
            (is (< (max-abs-diff ^doubles (:probs (nth (:cache b) i))
                                 ^doubles (:probs (nth (:cache c) i)))
                   1e-12))))))
    (testing "streaming carries sink state and round-trips checkpoints"
      (let [st0 (gla/init-stream-state m)
            snap (gla/snapshot-stream-state st0)]
        (is (contains? st0 :swa-sinks))
        (is (= 2 (long (:swa-sinks st0))))
        (is (= (vec sink-k) (vec ^doubles (:swa-sink-k st0))))
        (is (= (vec sink-v) (vec ^doubles (:swa-sink-v st0))))
        (is (not (identical? sink-k (:swa-sink-k st0))))
        (is (not (identical? (:swa-sink-k st0) (:swa-sink-k snap))))
        (when (pos? (alength ^doubles (:swa-sink-v snap)))
          (aset ^doubles (:swa-sink-v snap) 0
                (+ 1.0 (aget ^doubles (:swa-sink-v snap) 0)))
          (is (not= (vec ^doubles (:swa-sink-v st0))
                    (vec ^doubles (:swa-sink-v snap)))
              "snapshot sink arrays must be isolated"))
        (loop [prefix [] st st0]
          (let [want (gla/next-probs m prefix)
                got ^doubles (:probs st)]
            (dotimes [i 6]
              (is (< (Math/abs (- (aget want i) (aget got i))) 1e-11)
                  (str "sink stream mismatch prefix " prefix " i " i))))
          (when (< (count prefix) (count tokens))
            (let [tok (long (nth tokens (count prefix)))]
              (recur (conj prefix tok) (gla/stream-advance m st tok)))))
        (let [fresh (gla/init-stream-state m)
              s1 (gla/stream-advance m fresh 2)
              s2 (gla/stream-advance m (gla/restore-stream-state
                                        (gla/snapshot-stream-state fresh)) 2)]
          (is (< (max-abs-diff ^doubles (:probs s1) ^doubles (:probs s2)) 1e-12))
          (is (< (max-abs-diff ^doubles (:S s1) ^doubles (:S s2)) 1e-12))
          (is (= (vec ^doubles (:swa-sink-k s1))
                 (vec ^doubles (:swa-sink-k s2)))))))
    (testing "tied gate mode supports sinks in forward, backward and streaming"
      (let [tm (gla/init-model (assoc spec :gate-mode :tied))
            ts (gla/forward tm [1 2 0 4 5])
            tp (pure/forward tm [1 2 0 4 5])]
        (is (< (Math/abs (- (:loss ts) (:loss tp))) 1e-12))
        (let [tg (gla/backward tm ts)
              tpg (pure/backward tm tp)]
          (doseq [k (keys tg)]
            (is (< (max-abs-diff ^doubles (get tg k) ^doubles (get tpg k)) 1e-10)
                (str "tied sink gradient mismatch " k))))
        (let [st0 (gla/init-stream-state tm)]
          (loop [prefix [] st st0]
            (let [want (gla/next-probs tm prefix)
                  got ^doubles (:probs st)]
              (dotimes [i 6]
                (is (< (Math/abs (- (aget want i) (aget got i))) 1e-11))))
            (when (< (count prefix) 4)
              (recur (conj prefix (long (nth [1 2 0 4] (count prefix))))
                     (gla/stream-advance tm st (long (nth [1 2 0 4] (count prefix))))))))
        (let [errors (grad-max-errors tm [1 2 0 4])]
          (doseq [[k [err _]] errors]
            (is (< err 1e-4) (str "tied sink finite-diff mismatch " k " err " err))))))))

(deftest swa-sink-mass-grows-when-window-tokens-are-irrelevant
  (let [spec {:vocab 2 :d-in 1 :d-k 1 :d-v 1 :seed 5 :conv-kernel 1
              :swa-window 2 :d-swa 1 :swa-sinks 1 :d-ff 0}
        m (gla/init-model spec)]
    ;; Zero the model, then build an SWA branch whose window values are
    ;; always irrelevant while the sink value supplies the desired signal.
    (doseq [[_ ^doubles a] (:params m)]
      (dotimes [i (alength a)] (aset a i 0.0)))
    (let [p (:params m)]
      (aset ^doubles (:E p) 0 1.0)
      (aset ^doubles (:conv-k p) 0 1.0)
      (aset ^doubles (:bz p) 0 2.0)
      (aset ^doubles (:br p) 0 8.0)
      (aset ^doubles (:rms-g p) 0 1.0)
      (aset ^doubles (:Wqa p) 0 1.0)
      (aset ^doubles (:b_lag p) 0 3.0)
      (aset ^doubles (:b_lag p) 1 3.0)
      (aset ^doubles (:Wo p) 0 -1.0)
      (aset ^doubles (:Wo p) 1 1.0)
      (aset ^doubles (:swa-sink-v p) 0 0.5))
    (let [before (first (sink-masses m (gla/forward m [0 1])))
          trained (reduce (fn [model _]
                            (:model (gla/train-step! model [0 1] {:lr 0.2})))
                          m (range 30))
          after (first (sink-masses trained (gla/forward trained [0 1])))]
      (is (pos? before))
      (is (> after before) "sink attention mass should grow")
      (is (> after 0.5) "sink should absorb irrelevant window mass")
      (is (Double/isFinite (double (:loss (gla/forward trained [0 1]))))))))
