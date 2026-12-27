(ns holon.memory.gla-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.bench.baselines :as base]
            [holon.memory.gla :as gla]
            [holon.memory.gla.pure :as pure]
            [holon.rng :as rng]))

(defn- loss-of [model tokens]
  (let [f (gla/forward model tokens)]
    (/ (double (:loss f)) (double (max 1 (long (:n-pred f)))))))

(defn- gradient-statistics [model tokens]
  (let [fwd (gla/forward model tokens)
        grads (gla/backward model fwd)
        eps 1e-5
        mismatches
        (vec
         (for [k (sort (keys (:params model)))
               :let [^doubles p (get (:params model) k)
                     ^doubles gr (get grads k)
                     n (alength p)]
               i (range n)
               :let [orig (aget p i)
                     _ (aset p i (+ orig eps))
                     lp (loss-of model tokens)
                     _ (aset p i (- orig eps))
                     lm (loss-of model tokens)
                     _ (aset p i orig)
                     num (/ (- lp lm) (* 2.0 eps))
                     ana (aget gr i)
                     tol (+ 1e-7 (* 1e-5 (Math/abs ana)))]
               :when (>= (Math/abs (- num ana)) tol)]
           [k i ana num]))
        max-grads
        (into {} (for [k (keys (:params model))]
                   [k (let [^doubles gr (get grads k)]
                        (loop [i 0 m 0.0]
                          (if (< i (alength gr))
                            (recur (inc i) (max m (Math/abs (aget gr i))))
                            m)))]))]
    {:mismatches mismatches :max-grads max-grads :grads grads}))

(deftest gradients-match-finite-differences
  (testing "a trained model with a wider causal conv has accurate, non-trivial
            gradients on every parameter array, including gate and norm paths"
    (let [seqs [[0 1 2 3 4 0 1 2 3 4]
                [1 3 0 2 4 1 3 0 2 4]
                [4 2 1 0 3 4 2 1 0 3]]
          model (reduce (fn [m _]
                          (reduce (fn [m s] (:model (gla/train-step! m s {:lr 0.05}))) m seqs))
                        (gla/init-model {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :seed 3 :conv-kernel 4})
                        (range 20))
          {:keys [mismatches max-grads]} (gradient-statistics model [1 2 0 4])]
      (is (empty? mismatches)
          (str "gradient mismatches (first 5): " (pr-str (take 5 mismatches))))
      (doseq [[k mx] max-grads]
        (is (> mx 1e-3) (str "gradient array " k " is effectively zero: max " mx)))))
  (testing "SwiGLU FFN gradients are checked on every new array"
    (let [seqs [[0 1 2 3 4 0 1 2 3 4]
                [1 3 0 2 4 1 3 0 2 4]
                [4 2 1 0 3 4 2 1 0 3]]
          model (reduce (fn [m _]
                          (reduce (fn [m s] (:model (gla/train-step! m s {:lr 0.05}))) m seqs))
                        (gla/init-model {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :d-ff 4
                                         :seed 3 :conv-kernel 4})
                        (range 20))
          {:keys [mismatches max-grads]} (gradient-statistics model [1 2 0 4])]
      (is (empty? mismatches)
          (str "FFN gradient mismatches (first 5): " (pr-str (take 5 mismatches))))
      (doseq [[k mx] max-grads]
        (is (> mx 1e-3) (str "FFN gradient array " k " is effectively zero: max " mx)))
      (doseq [k [:Wup :bup :Wgate :bgate :Wdown :bdown]]
        (is (contains? max-grads k) (str "missing gradient for " k)))))
  (testing "sliding-window attention gradients are checked on every new array"
    (let [seqs [[0 1 2 3 4 0 1 2 3 4]
                [1 3 0 2 4 1 3 0 2 4]
                [4 2 1 0 3 4 2 1 0 3]]
          model (reduce (fn [m _]
                          (reduce (fn [m s] (:model (gla/train-step! m s {:lr 0.05}))) m seqs))
                        (gla/init-model {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :d-ff 4
                                         :swa-window 4 :d-swa 3 :seed 3 :conv-kernel 4})
                        (range 20))
          {:keys [mismatches max-grads]} (gradient-statistics model [1 2 0 4])]
      (is (empty? mismatches)
          (str "SWA gradient mismatches (first 5): " (pr-str (take 5 mismatches))))
      (doseq [[k mx] max-grads]
        (is (> mx 1e-4) (str "SWA gradient array " k " is effectively zero: max " mx))))
    (let [seqs [[0 1 2 3 4 0 1 2 3 4]
                [1 3 0 2 4 1 3 0 2 4]
                [4 2 1 0 3 4 2 1 0 3]]
          model (reduce (fn [m _]
                          (reduce (fn [m s] (:model (gla/train-step! m s {:lr 0.05}))) m seqs))
                        (gla/init-model {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :swa-window 4
                                         :d-swa 3 :seed 3 :conv-kernel 4})
                        (range 20))
          {:keys [max-grads]} (gradient-statistics model [1 2 0 4])]
      (doseq [k [:Wqa :Wka :Wva :b_lag]]
        (is (> (double (get max-grads k)) 1e-3) (str "SWA gradient array " k " too small"))
        (is (contains? max-grads k) (str "missing SWA gradient for " k))))))

(deftest convolution-matches-reference-for-any-kernel
  (doseq [K [1 2 3 4 5]]
    (testing (str "kernel " K)
      (let [spec {:vocab 5 :d-in 3 :d-k 2 :d-v 2 :seed 7 :conv-kernel K}
            m (gla/init-model spec)
            toks [1 3 0 2 4]
            f (gla/forward m toks)
            E ^doubles (:E (:params m))
            ck ^doubles (:conv-k (:params m))
            cb ^doubles (:conv-b (:params m))
            ref (fn [t i]
                  (loop [l 0 acc (aget cb i)]
                    (if (< l K)
                      (recur (inc l)
                             (if (>= (- t l) 0)
                               (+ acc (* (aget ck (+ (* (long i) K) l))
                                         (aget E (+ (* (long (nth toks (- t l))) 3) i))))
                               acc))
                      acc)))]
        (doseq [t (range (count toks))]
          (let [^doubles e (:e (nth (:cache f) t))]
            (dotimes [i 3]
              (is (< (Math/abs (- (aget e i) (ref t i))) 1e-12)
                  (str "K " K " t " t " i " i))))))))
  (testing "invalid kernel and dimensions are rejected"
    (is (thrown? Exception (gla/init-model {:vocab 5 :d-in 4 :conv-kernel 0})))
    (is (thrown? Exception (gla/init-model {:vocab 5 :d-in 0})))
    (is (thrown? Exception (gla/init-model {:vocab 5 :d-k -1})))))

(deftest weight-decay-is-decoupled-adamw
  (let [m (gla/init-model {:vocab 4 :d-in 3 :d-k 2 :d-v 2 :seed 2})
        _ (aset ^doubles (get (:params m) :Wo) 0 0.5)
        lr 0.1
        wd 0.01
        m20 (reduce (fn [m _] (:model (gla/train-step! m [1] {:lr lr :weight-decay wd})))
                    m (range 20))
        p0 (aget ^doubles (get (:params m20) :Wo) 0)
        expect (* 0.5 (Math/pow (- 1.0 (* lr wd)) 20.0))]
    (is (< (Math/abs (- p0 expect)) 1e-12)
        (str "zero-gradient weight should get AdamW decay x(1-lr*wd)^20: " p0 " vs " expect))
    (is (> p0 0.48) "decay is proportional, not a full learning-rate step")))

(deftest weight-decay-skips-biases-and-rms-gain
  (let [m (gla/init-model {:vocab 4 :d-in 3 :d-k 2 :d-v 2 :seed 2})
        params (:params m)
        set-param! (fn [k idx v] (let [^doubles a (get params k)] (aset a idx v)))
        get-param (fn [k idx] (let [^doubles a (get params k)] (aget a idx)))]
    ;; a one-token sequence has no next-token loss, so gradients are zero
    (set-param! :bo 0 1.0)
    (set-param! :bg 0 -0.75)
    (set-param! :bz 0 0.5)
    (set-param! :br 0 0.25)
    (set-param! :conv-b 0 0.9)
    (set-param! :rms-g 0 2.0)
    (set-param! :Wo 0 0.5)
    (let [m' (:model (gla/train-step! m [1] {:lr 0.1 :weight-decay 1.0}))
          params' (:params m')]
      (doseq [[k idx] [[:bo 0] [:bg 0] [:bz 0] [:br 0] [:conv-b 0] [:rms-g 0]]]
        (let [^doubles a (get params' k)]
          (is (= (get-param k idx) (aget a idx)) (str "non-decayed param changed: " k))))
      (let [^doubles wo (get params' :Wo)]
        (is (< (Math/abs (aget wo 0)) (Math/abs 0.5)) "matrix weight is decayed")))))

(deftest schedule-lr-mult-is-horizon-free-wsd
  "SI-1's 1-sqrt WSD schedule, adapted to holon's continual regime: linear warmup
  then 1/sqrt(t) decay floored at :min-ratio, with no total-steps horizon so it
  keeps working as steps accrue without bound. nil sched is constant lr."
  (let [s {:warmup 100 :min-ratio 0.1}]
    (is (= 1.0 (gla/schedule-lr-mult 50)) "nil schedule is constant lr")
    (is (= 1.0 (gla/schedule-lr-mult 0 nil)) "nil schedule at t=0")
    (is (< (Math/abs (- (gla/schedule-lr-mult 0 s) 0.0)) 1e-9) "lr starts at 0")
    (is (< (Math/abs (- (gla/schedule-lr-mult 50 s) 0.5)) 1e-9) "linear warmup midpoint")
    (is (< (Math/abs (- (gla/schedule-lr-mult 100 s) 1.0)) 1e-9) "warmup completes at 1")
    (is (< (Math/abs (- (gla/schedule-lr-mult 400 s) 0.5)) 1e-9) "1/sqrt decay at 4x warmup")
    (is (< (Math/abs (- (gla/schedule-lr-mult 1000000 s) 0.1)) 1e-9) "decay floors at min-ratio")))

(deftest cautious-weight-decay-gates-on-update-sign
  "Cautious Weight Decay (SI-1): decay is applied only where the update direction
  agrees in sign with the parameter, so it never decays against the learning
  direction. On a real (nonzero-gradient) sequence this measurably changes the
  update vs plain AdamW, and leaves a positive weight larger in magnitude because
  it skips decay on the elements whose update opposes the parameter."
  (let [seqs [[0 1 2 3 4 0 1 2 3 4] [1 3 0 2 4 1 3 0 2 4] [4 2 1 0 3 4 2 1 0 3]
              [0 0 1 2 3 4 0 1 2] [2 3 4 0 1 2 3 4 0] [1 1 2 3 4 0 0 1 2]]
        run (fn [cautious]
              (let [m (gla/init-model {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :seed 3 :conv-kernel 4})
                    _ (aset ^doubles (get (:params m) :Wo) 0 0.5)]
                (reduce (fn [m s] (:model (gla/train-step! m s {:lr 0.05 :weight-decay 0.5 :cautious-wd cautious})))
                        m seqs)))
        mc (run true)
        mn (run false)
        pc (aget ^doubles (get (:params mc) :Wo) 0)
        pn (aget ^doubles (get (:params mn) :Wo) 0)]
    (is (not (= pc pn))
        (str "cautious decay must differ from plain AdamW on a real gradient: " pc " vs " pn))
    (is (> (Math/abs (- pc pn)) 0.0)
        (str "the gating produced a measurable difference: " pc " vs " pn))))

(deftest cautious-and-scheduled-options-train-finitely
  ":cautious-wd and :lr-schedule compose in a continuous train loop without NaN;"
  (let [sched {:warmup 3 :min-ratio 0.5}
        seqs [[0 1 2 3 4 0 1 2 3 4] [1 3 0 2 4 1 3 0 2 4] [4 2 1 0 3 4 2 1 0 3] [0 0 1 2 3 4 0 1 2]]
        losses (loop [m (gla/init-model {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :seed 3 :conv-kernel 4}) i 0 acc []]
                 (if (< i 8)
                   (let [r (gla/train-step! m (nth seqs (mod i 4)) {:lr 0.05 :lr-schedule sched :cautious-wd true})]
                     (recur (:model r) (inc i) (conj acc (double (:loss r)))))
                   acc))]
    (is (= 8 (count losses)))
    (is (every? #(and (>= % 0.0) (< (Math/abs %) Double/MAX_VALUE)) losses)
        (str "losses must stay finite, got " losses))))

(deftest init-is-deterministic
  (let [spec {:vocab 4 :d-in 3 :d-k 2 :d-v 2 :seed 11}
        a (gla/init-model spec)
        b (gla/init-model spec)
        c (gla/init-model (assoc spec :seed 12))]
    (doseq [k (keys (:params a))]
      (is (= (vec ^doubles (get (:params a) k))
             (vec ^doubles (get (:params b) k)))
          (str "same seed differs for " k)))
    (is (not= (vec ^doubles (get (:params a) :E))
              (vec ^doubles (get (:params c) :E))))))

(deftest training-beats-bigram-on-context-dependent-sequences
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5]
              [0 1 2 4 5 3 0 1 2 4 5 3]
              [5 4 3 2 1 0 5 4 3 2 1 0]]
        model (gla/init-model {:vocab 6 :d-in 8 :d-k 6 :d-v 4 :seed 5})
        initial (gla/evaluate model seqs)
        opts {:lr 0.05}
        model (reduce (fn [m _]
                        (reduce (fn [m s] (:model (gla/train-step! m s opts))) m seqs))
                      model (range 300))
        final (gla/evaluate model seqs)
        bm (base/bigram-evaluate (base/bigram-fit seqs 6) seqs)]
    (is (< (:loss final) (* 0.25 (:loss initial)))
        (str "initial loss " (:loss initial) " final " (:loss final)))
    (is (> (:accuracy final) 0.95)
        (str "accuracy " (:accuracy final)))
    (testing "beats a matched online bigram baseline on the same sequences"
      (is (< (:loss final) (:loss bm))
          (str "gla " (:loss final) " bigram " (:loss bm)))
      (is (> (:accuracy final) (:accuracy bm))
          (str "gla acc " (:accuracy final) " bigram " (:accuracy bm))))))

(deftest spiking-readout-approximates-dense-gla-output
  (let [seqs [[0 1 2 3 4 5 0 1 2 3 4 5] [0 1 2 4 5 3 0 1 2 4 5 3]]
        model (reduce (fn [m _]
                        (reduce (fn [m s] (:model (gla/train-step! m s {:lr 0.05}))) m seqs))
                      (gla/init-model {:vocab 6 :d-in 8 :d-k 6 :d-v 4 :seed 5}) (range 100))
        f (gla/forward model (first seqs))
        o ^doubles (:o (peek (:cache f)))
        sr (gla/spiking-readout model o)]
    (is (< (:relative-error sr) 0.15) (str "relative error " (:relative-error sr)))
    (is (> (:sparsity sr) 0.3) (str "sparsity " (:sparsity sr)))
    (is (= 6 (alength ^doubles (:logits sr))))))

(deftest score-stream-matches-evaluate-on-one-passage
  (let [model (gla/init-model {:vocab 6 :d-in 8 :d-k 6 :d-v 4 :seed 5})
        passage [0 1 2 3 4 5 0 1 2 3 4 5 0 1 2 3 4 5]]
    (is (= (:loss (gla/score-stream model passage))
           (:loss (gla/evaluate model [passage]))))
    (is (< (:loss (gla/score-stream model passage)) 2.0))))

(deftest streaming-next-probs-matches-prefix-scoring
  (doseq [K [1 3 4]
          dff [0 4]
          [W dswa] [[0 2] [1 2] [4 2] [8 2] [4 3]]]
    (let [model (gla/init-model {:vocab 6 :d-in 4 :d-k 3 :d-v 2 :seed 9 :conv-kernel K
                                 :d-ff dff :swa-window W :d-swa dswa})
          tokens [1 2 0 4 5 3]
          st0 (gla/init-stream-state model)]
      (is (= (vec (gla/next-probs model [])) (vec (:probs st0))))
      (when (pos? W)
        (is (= #{:S :recent :probs :swa-k :swa-v :swa-n} (set (keys st0)))))
      (loop [prefix [] st st0]
        (let [expected (gla/next-probs model prefix)
              got ^doubles (:probs st)]
          (dotimes [i 6]
            (is (< (Math/abs (- (aget expected i) (aget got i))) 1e-12)
                (str "K " K " d-ff " dff " W " W " d-swa " dswa " prefix " prefix " class " i)))
          (when (< (count prefix) (count tokens))
            (let [tok (long (nth tokens (count prefix)))]
              (recur (conj prefix tok) (gla/stream-advance model st tok)))))))))

(deftest parameter-counts-match-documented-shapes
  (is (= 7360 (gla/param-count (gla/init-model {:vocab 256 :d-in 12 :d-k 12 :d-v 12}))))
  (is (= 8284 (gla/param-count (gla/init-model {:vocab 256 :d-in 12 :d-k 12 :d-v 12 :d-ff 24}))))
  (is (= 7808 (gla/param-count (gla/init-model {:vocab 256 :d-in 12 :d-k 12 :d-v 12 :swa-window 16}))))
  (is (= 8732 (gla/param-count (gla/init-model {:vocab 256 :d-in 12 :d-k 12 :d-v 12 :d-ff 24 :swa-window 16}))))
  (is (= 12960 (gla/param-count (gla/init-model {:vocab 256 :d-in 24 :d-k 16 :d-v 16 :conv-kernel 3}))))
  (is (= 14576 (gla/param-count (gla/init-model {:vocab 256 :d-in 24 :d-k 16 :d-v 16 :conv-kernel 3 :d-ff 32}))))
  (is (= 14144 (gla/param-count (gla/init-model {:vocab 256 :d-in 24 :d-k 16 :d-v 16 :conv-kernel 3 :swa-window 32}))))
  (is (= 15760 (gla/param-count (gla/init-model {:vocab 256 :d-in 24 :d-k 16 :d-v 16 :conv-kernel 3 :d-ff 32 :swa-window 32}))))
  (is (= 36 (- (gla/param-count (gla/init-model {:vocab 4 :d-in 4 :d-k 2 :d-v 2 :swa-window 4 :d-swa 3}))
                (gla/param-count (gla/init-model {:vocab 4 :d-in 4 :d-k 2 :d-v 2})))))
  (is (not-any? #{:Wup :bup :Wgate :bgate :Wdown :bdown}
                (keys (:params (gla/init-model {:vocab 4 :d-in 3 :d-k 2 :d-v 2 :d-ff 0})))))
  (is (not-any? #{:Wqa :Wka :Wva :b_lag}
                (keys (:params (gla/init-model {:vocab 4 :d-in 3 :d-k 2 :d-v 2 :swa-window 0})))))
  (is (thrown? Exception (gla/init-model {:vocab 4 :d-in 3 :d-ff -1})))
  (is (thrown? Exception (gla/init-model {:vocab 4 :d-in 3 :swa-window -1})))
  (is (thrown? Exception (gla/init-model {:vocab 4 :d-in 3 :swa-window 2 :d-swa 0}))))

(deftest ffn-zero-down-is-identity-and-disabled-path-matches
  (let [spec {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :seed 7 :conv-kernel 4}
        tokens [1 2 0 4 1]
        m0 (gla/init-model (assoc spec :d-ff 0))
        mff (gla/init-model (assoc spec :d-ff 4))
        p0 (:params m0)
        pf (:params mff)]
    (doseq [k (keys p0)]
      (is (= (vec ^doubles (get p0 k)) (vec ^doubles (get pf k)))
          (str "base parameter draw changed when d-ff > 0: " k)))
    (doseq [k [:Wdown :bdown]]
      (let [^doubles a (get pf k)]
        (dotimes [i (alength a)] (aset a i 0.0))))
    (let [f0 (gla/forward m0 tokens)
          f4 (gla/forward mff tokens)
          g0 (gla/backward m0 f0)
          g4 (gla/backward mff f4)
          s0 (gla/init-stream-state m0)
          s4 (gla/init-stream-state mff)
          st0 (:probs (gla/stream-advance m0 s0 1))
          st4 (:probs (gla/stream-advance mff s4 1))]
      (is (= (:loss f0) (:loss f4)) "zero Wdown/bdown leaves the forward pass exactly unchanged")
      (doseq [[a b] (map vector (:cache f0) (:cache f4))]
        (is (= (vec ^doubles (:o a)) (vec ^doubles (:o b)))))
      (is (= (vec ^doubles (:final-state f0)) (vec ^doubles (:final-state f4))))
      (doseq [k (keys g0)]
        (is (= (vec ^doubles (get g0 k)) (vec ^doubles (get g4 k)))
            (str "base gradient changed when FFN output is zeroed: " k)))
      (is (= (vec st0) (vec st4)) "streaming matches when FFN output is zeroed")))
  (testing "d-ff 0 stays bit-identical to a model without the field"
    (let [spec {:vocab 6 :d-in 4 :d-k 3 :d-v 2 :seed 9 :conv-kernel 4}
          m1 (gla/init-model spec)
          m2 (gla/init-model (assoc spec :d-ff 0))
          tokens [1 2 0 4 5 3]
          f1 (gla/forward m1 tokens)
          f2 (gla/forward m2 tokens)]
      (is (not (contains? (:params m1) :Wup)))
      (is (= (set (keys (:params m1))) (set (keys (:params m2)))))
      (is (= 5 (:n-pred f1)))
      (is (= (:loss f1) (:loss f2)))
      (is (= (mapv (fn [step] (vec ^doubles (:o step))) (:cache f1))
             (mapv (fn [step] (vec ^doubles (:o step))) (:cache f2))))
      (is (= (vec ^doubles (:final-state f1)) (vec ^doubles (:final-state f2)))))))

(deftest native-kernels-match-reference-values
  (let [close? (fn [exp act]
                 (< (Math/abs (- (double exp) (double act))) 1e-12))
        closev (fn [exp act]
                 (and (= (count exp) (count act))
                      (every? true? (map close? exp act))))
        m (gla/init-model {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :seed 3 :conv-kernel 4})
        toks [1 2 0 4]
        f (gla/forward m toks)
        g (gla/backward m f)
        step (first (:cache f))
        sm (gla/init-model {:vocab 6 :d-in 4 :d-k 3 :d-v 2 :seed 9 :conv-kernel 4})
        st (reduce (fn [st tok] (gla/stream-advance sm st tok))
                   (gla/init-stream-state sm) [1 2 0 4 5 3])
        mm (gla/init-model {:vocab 256 :d-in 12 :d-k 12 :d-v 12 :seed 1})
        gr (rng/make-rng 3)
        mtoks (vec (repeatedly 32 (fn [] (rng/next-int! gr 256))))
        mf (gla/forward mm mtoks)
        mg (gla/backward mm mf)]
    (testing "forward values and cache fields match the reference implementation"
      (is (close? 4.828280831351363 (:loss f)))
      (is (= 3 (:n-pred f)))
      (is (closev [0.004917823536276746 -0.002794921181366892 0.0014638718371283283
                   -8.122856683510328E-4 -4.8173895488247653E-4 -1.1910347978227843E-4]
                  (:final-state f)))
      (is (= [:S :e :emb :g :k :logits :o :o-gated :o-pre :probs :q :rgate :rms :sil
              :target :token :v :z :zg]
             (sort (keys step))))
      (is (close? -0.11909557431177634 (aget ^doubles (:e step) 0))))
    (testing "backward gradients match the reference implementation"
      (is (closev [-0.003291269916122001 -0.003782025683152189 0.0017004715038097258
                   0.00980590386551189 7.502397207973451E-4 0.002320551213378208
                   0.001142255157506056 0.0030005748012810205 -0.0011167260633310912
                   0.002777429887814215 -3.8273872455110014E-4 0.0073495131034840774
                   0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0]
                  (:E g)))
      (is (close? 1.1926223897340549E-18 (reduce + (vec (:Wo g)))))
      (is (close? 171.91382975242553 (:loss mf)))
      (is (close? 0.01131600404464013 (reduce + (vec (:E mg)))))
      (is (close? 0.004592060586999269
                  (reduce max (map Math/abs (vec (:Wo mg)))))))
    (testing "stream advance matches the reference implementation"
      (is (closev [0.15973460672115963 0.18796752921078508 0.15126398492654236
                   0.15259213441635053 0.19140785290438667 0.1570338918207756]
                  (:probs st)))
      (is (closev [-0.0033970337727049146 -0.004382621814774707 -0.012588367959545786
                   -0.021287962417289374 -0.010202095752898536 -0.016557077776936747]
                  (:S st))))))

(deftest stream-state-is-fresh-and-keeps-minimal-shape
  (let [st0 (gla/init-stream-state {:vocab 4 :d-k 2 :d-v 2})]
    (is (= #{:S :recent :probs} (set (keys st0)))))
  (let [a (gla/init-model {:vocab 6 :d-in 4 :d-k 3 :d-v 2 :seed 9 :conv-kernel 4})
        b (gla/init-model {:vocab 6 :d-in 4 :d-k 3 :d-v 2 :seed 10 :conv-kernel 4})
        fresh-a (gla/init-stream-state a)
        got-b (:probs (gla/stream-advance b fresh-a 4))
        expected-b (gla/next-probs b [4])
        got-a (:probs (gla/stream-advance a fresh-a 4))
        expected-a (gla/next-probs a [4])]
    (dotimes [i 6]
      (is (< (Math/abs (- (aget expected-b i) (aget got-b i))) 1e-12)
          (str "state built from a must not run b with a's params at " i))
      (is (< (Math/abs (- (aget expected-a i) (aget got-a i))) 1e-12)))
    ;; in-place parameter mutation must be visible with the same state
    (let [before (vec (:probs (gla/stream-advance a fresh-a 4)))]
      (aset ^doubles (get-in a [:params :bo]) 0 5.0)
      (let [after (:probs (gla/stream-advance a fresh-a 4))
            expected (gla/next-probs a [4])]
        (is (not= before (vec after)))
        (dotimes [i 6]
          (is (< (Math/abs (- (aget expected i) (aget after i))) 1e-12)))))))

(deftest token-and-target-validation-throws
  (let [m (gla/init-model {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :seed 3})]
    (doseq [bad [[5 1] [1 5 2] [-1 1] [1 -1]]]
      (is (thrown? Exception (gla/forward m bad)) (str "forward " bad)))
    (doseq [bad [5 -1]]
      (is (thrown? Exception (gla/stream-advance m (gla/init-stream-state m) bad))))
    (is (thrown? Exception (gla/next-probs m [5])))
    (is (thrown? Exception (gla/score-stream m [1 5])))
    (is (thrown? Exception (gla/evaluate m [[1 5]])))
    (let [f (into {} (gla/forward m [1 2 0]))
          bad-tok (update f :cache (fn [c] (assoc c 0 (assoc (first c) :token 9))))
          bad-tgt (update f :cache (fn [c] (assoc c 0 (assoc (first c) :target 9))))]
      (is (thrown? Exception (gla/backward m bad-tok)))
      (is (thrown? Exception (gla/backward m bad-tgt))))))

(deftest backward-accepts-metadata-stripped-forward-map
  (let [m (gla/init-model {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :seed 3 :conv-kernel 4})
        f (gla/forward m [1 2 0 4])
        g1 (gla/backward m f)
        g2 (gla/backward m (into {} f))]
    (doseq [k [:E :conv-k :conv-b :Wq :Wk :Wv :Wg :bg :Wz :bz :Wr :br
               :rms-g :Wo :bo]]
      (is (= (vec ^doubles (get g1 k)) (vec ^doubles (get g2 k)))
          (str "stripped forward gradient differs for " k)))))

(deftest nan-loss-and-targetless-gradients-propagate
  (let [m (gla/init-model {:vocab 3 :d-in 2 :d-k 2 :d-v 2 :seed 1})]
    (aset ^doubles (get-in m [:params :bo]) 0 Double/NaN)
    (let [f (gla/forward m [1 2 0 1])]
      (is (Double/isNaN (double (:loss f)))))
    (aset ^doubles (get-in m [:params :bo]) 0 0.0)
    (aset ^doubles (get-in m [:params :Wo]) 0 Double/NaN)
    (let [f (gla/forward m [1])
          g (gla/backward m f)]
      (is (Double/isNaN (aget ^doubles (:rms-g g) 0))))))


(deftest swa-is-causal-and-limited-to-its-window
  (let [spec {:vocab 4 :d-in 2 :d-k 2 :d-v 2 :seed 5 :conv-kernel 1
              :swa-window 3 :d-swa 2}
        m (gla/init-model spec)
        params (:params m)]
    ;; zero the GLA recurrent path so only the SWA branch carries token content
    (doseq [k [:Wq :Wk :Wv :Wg :Wz :Wr :bg :bz :br]]
      (let [^doubles a (get params k)]
        (dotimes [i (alength a)] (aset a i 0.0))))
    (aset ^doubles (get params :bz) 0 1.0)
    (aset ^doubles (get params :bz) 1 1.0)
    (let [tokens [0 1 2 3 0 1 2 3]
          f1 (gla/forward m tokens)
          changed-first (assoc tokens 0 1)
          f2 (gla/forward m changed-first)
          changed-last (assoc tokens (dec (count tokens)) 0)
          f3 (gla/forward m changed-last)
          logits (fn [f t] (vec ^doubles (:logits (nth (:cache f) t))))
          probs (fn [f t] (vec ^doubles (:probs (nth (:cache f) t))))]
      (is (not= (logits f1 0) (logits f2 0))
          "changing token 0 changes its own attention output")
      (doseq [t (range 3 (count tokens))]
        (is (= (logits f1 t) (logits f2 t))
            (str "causal leak from token 0 at t=" t))
        (is (= (probs f1 t) (probs f2 t))))
      (doseq [t (range 0 (dec (count tokens)))]
        (is (= (logits f1 t) (logits f3 t))
            (str "future token changed earlier output at t=" t))))))

(deftest swa-stream-state-supports-minimal-maps
  (let [m (gla/init-model {:vocab 5 :d-in 3 :d-k 2 :d-v 2 :swa-window 4 :d-swa 3 :seed 4})
        st0 (gla/init-stream-state m)
        full (gla/stream-advance m st0 2)
        minimal (select-keys st0 [:S :recent :probs])
        from-min (gla/stream-advance m minimal 2)]
    (is (= #{:S :recent :probs :swa-k :swa-v :swa-n} (set (keys st0))))
    (is (= 1 (:swa-n full)))
    (is (= (vec ^doubles (:probs full)) (vec ^doubles (:probs from-min))))
    (is (= (vec ^doubles (:S full)) (vec ^doubles (:S from-min))))))


(deftest backward-accepts-metadata-stripped-forward-map-with-swa-and-ffn
  (let [m (gla/init-model {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :d-ff 4
                           :swa-window 4 :d-swa 3 :seed 3 :conv-kernel 4})
        f (gla/forward m [1 2 0 4 1])
        g1 (gla/backward m f)
        g2 (gla/backward m (into {} f))]
    (is (= (set (keys g1)) (set (keys g2))))
    (doseq [k (keys g1)]
      (is (= (vec ^doubles (get g1 k)) (vec ^doubles (get g2 k)))
          (str "stripped SWA/FFN forward gradient differs for " k)))))


(deftest pure-jolt-reference-matches-native-ffn-and-swa
  (let [close? (fn [a b] (< (Math/abs (- (double a) (double b))) 1e-12))
        maxd (fn [^doubles a ^doubles b]
               (loop [i 0 m 0.0]
                 (if (< i (alength a))
                   (recur (inc i) (max m (Math/abs (- (aget a i) (aget b i)))))
                   m)))
        tokens [1 2 0 4 5 3]]
    (doseq [opts [{:d-ff 0 :swa-window 0}
                  {:d-ff 4 :swa-window 0}
                  {:d-ff 0 :swa-window 4 :d-swa 3}
                  {:d-ff 4 :swa-window 4 :d-swa 3}]]
      (let [m (gla/init-model (merge {:vocab 6 :d-in 4 :d-k 3 :d-v 2
                                      :seed 9 :conv-kernel 3} opts))
            fn (gla/forward m tokens)
            fp (pure/forward m tokens)
            gn (gla/backward m fn)
            gp (pure/backward m fp)
            gp-stripped (pure/backward m (into {} fp))]
        (is (close? (:loss fn) (:loss fp)) (str opts " loss"))
        (is (= (:n-pred fn) (:n-pred fp)))
        (is (= (mapv (comp set keys) (:cache fn))
               (mapv (comp set keys) (:cache fp))))
        (doseq [[a b] (map vector (:cache fn) (:cache fp))]
          (doseq [k [:emb :e :q :k :v :z :g :zg :sil :S :rgate :o-pre :o-gated :o :logits :probs]]
            (is (< (maxd (get a k) (get b k)) 1e-12) (str opts " " k)))
          (when (pos? (long (or (:swa-window opts) 0)))
            (doseq [k [:q-swa :k-swa :v-swa]]
              (is (< (maxd (get a k) (get b k)) 1e-12) (str opts " " k)))))
        (is (= (set (keys gn)) (set (keys gp)))
            (str opts " grad keys"))
        (doseq [k (keys gn)]
          (is (< (maxd (get gn k) (get gp k)) 1e-12)
              (str opts " grad " k " differs"))
          (is (= (vec ^doubles (get gp k)) (vec ^doubles (get gp-stripped k)))))
        (is (= (vec ^doubles (:final-state fn))
               (vec ^doubles (:final-state fp))))))
    (testing "one train step matches model state and metrics"
      (let [spec {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :seed 3 :conv-kernel 4
                  :d-ff 4 :swa-window 4 :d-swa 3}
            m1 (gla/init-model spec)
            m2 (gla/init-model spec)
            rn (gla/train-step! m1 [1 2 0 4] {:lr 0.05 :weight-decay 0.01})
            rp (pure/train-step! m2 [1 2 0 4] {:lr 0.05 :weight-decay 0.01})
            maxd (fn [^doubles a ^doubles b]
                   (loop [i 0 m 0.0]
                     (if (< i (alength a))
                       (recur (inc i) (max m (Math/abs (- (aget a i) (aget b i)))))
                       m)))]
        (is (< (Math/abs (- (:loss rn) (:loss rp))) 1e-12))
        (is (< (Math/abs (- (:accuracy rn) (:accuracy rp))) 1e-12))
        (doseq [k (keys (:params m1))]
          (is (< (maxd (get-in rn [:model :params k]) (get-in rp [:model :params k])) 1e-12)
              (str "train-step param differs " k)))))))


(deftest weight-decay-covers-ffn-and-swa-matrices
  (let [m (gla/init-model {:vocab 4 :d-in 3 :d-k 2 :d-v 2 :d-ff 4
                           :swa-window 4 :d-swa 2 :seed 2})
        params (:params m)
        set-param! (fn [k idx v] (let [^doubles a (get params k)] (aset a idx v)))
        get-param (fn [k idx] (let [^doubles a (get params k)] (aget a idx)))]
    (doseq [k [:Wo :Wup :Wgate :Wdown :Wqa :Wka :Wva]]
      (set-param! k 0 0.5))
    (doseq [k [:bup :bgate :bdown :b_lag]]
      (set-param! k 0 0.25))
    (let [m' (:model (gla/train-step! m [1] {:lr 0.1 :weight-decay 1.0}))
          params' (:params m')
          get-param' (fn [k idx] (let [^doubles a (get params' k)] (aget a idx)))]
      (doseq [k [:Wo :Wup :Wgate :Wdown :Wqa :Wka :Wva]]
        (is (< (Math/abs (get-param' k 0)) (Math/abs 0.5)) (str "matrix not decayed: " k)))
      (doseq [k [:bup :bgate :bdown :b_lag]]
        (is (= (get-param k 0) (get-param' k 0)) (str "bias/lag bias decayed: " k))))))

(deftest stream-advance-reads-live-parameter-arrays-without-mutating-them
  (let [spec {:vocab 7 :d-in 3 :d-k 2 :d-v 2 :d-ff 4 :swa-window 3
              :d-swa 2 :seed 5 :conv-kernel 3}
        m (gla/init-model spec)
        st (gla/init-stream-state m)
        snapshot (fn [] (into {} (for [[k ^doubles a] (:params m)]
                                   [k (vec a)])))
        before (snapshot)
        _ (gla/stream-advance m st 0)
        after (snapshot)]
    (testing "stream-advance does not mutate parameter arrays or state"
      (is (= before after)))
    (testing "in-place updates to every packed parameter group are observed"
      (let [params (:params m)
            bump! (fn [k idx delta]
                    (let [^doubles a (get params k)]
                      (aset a idx (+ (aget a idx) delta))))
            put! (fn [k idx v]
                   (let [^doubles a (get params k)]
                     (aset a idx v)))]
        (doseq [[k idx delta]
                [[:conv-k 0 0.25] [:conv-b 0 0.1] [:Wq 0 0.2] [:Wk 1 -0.1]
                 [:Wv 0 0.3] [:Wg 1 0.15] [:bg 0 0.05] [:Wz 0 -0.2]
                 [:bz 1 0.1] [:Wr 0 0.05] [:br 1 -0.05] [:Wup 0 0.2]
                 [:bup 0 0.1] [:Wgate 0 -0.1] [:bgate 1 0.05]
                 [:Wdown 0 0.1] [:bdown 1 0.1] [:Wqa 0 0.2]
                 [:Wka 0 -0.1] [:Wva 0 0.15] [:b_lag 0 0.2]]]
          (bump! k idx delta))
        (put! :rms-g 0 1.3)
        (put! :bo 0 0.4))
      (let [got (:probs (gla/stream-advance m st 0))
            expected (gla/next-probs m [0])]
        (dotimes [i 7]
          (is (< (Math/abs (- (aget ^doubles expected i)
                              (aget ^doubles got i)))
                 1e-12)
              (str "mutated parameter not observed at " i)))))))

(deftest stream-advance-microbench-without-per-token-repack
  (let [bench (fn [f warm n]
                (dotimes [_ warm] (f))
                (let [ts (double-array n)]
                  (dotimes [i n]
                    (let [t0 (System/nanoTime)]
                      (f)
                      (aset ts i (/ (double (- (System/nanoTime) t0)) 1000.0))))
                  (let [s (java.util.Arrays/copyOf ts (int n))]
                    (java.util.Arrays/sort s)
                    [(aget s 0) (aget s (quot n 2))])))
        m (gla/init-model {:vocab 256 :d-in 12 :d-k 12 :d-v 12
                           :d-ff 24 :swa-window 16 :seed 1})
        st (gla/init-stream-state m)
        results (vec (repeatedly 3 #(bench #(gla/stream-advance m st 5) 40 400)))
        min-us (reduce min (map first results))
        best-med (reduce min (map second results))]
    (println (format "GLA stream-advance combined dff24 W16 min %.2f us med %.2f us"
                     (double min-us) (double best-med)))
    ;; baseline at HEAD packed every weight matrix per token (~16 us min);
    ;; timing is informational by default (CI/load-sensitive), gated with
    ;; HOLON_PERF_ASSERT=1.
    (when (= "1" (System/getenv "HOLON_PERF_ASSERT"))
      (is (< min-us 14.0)
          (str "stream-advance min " min-us " us suggests per-token repacking")))))

(deftest backward-targetless-skips-zero-multiply-work
  (let [spec {:vocab 6 :d-in 3 :d-k 2 :d-v 2 :d-ff 4 :swa-window 3
              :d-swa 2 :seed 4 :conv-kernel 3}
        m (gla/init-model spec)
        toks [1 2 0 4]
        f (gla/forward m toks)
        fp (pure/forward m toks)
        same? (fn [x y]
                (or (= x y)
                    (and (Double/isNaN x) (Double/isNaN y))
                    (< (Math/abs (- x y)) 1e-12)))
        compare-grads (fn [gn gp label]
                        (is (= (set (keys gn)) (set (keys gp)))
                            (str label " grad keys"))
                        (doseq [k (keys gn)]
                          (let [^doubles a (get gn k)
                                ^doubles b (get gp k)]
                            (dotimes [i (alength a)]
                              (is (same? (aget a i) (aget b i))
                                  (str label " grad mismatch " k " " i
                                       " native=" (aget a i)
                                       " pure=" (aget b i)))))))]
    (testing "all-targetless finite gradients are exact zeros and match pure"
      (let [neg (assoc f :cache (mapv #(assoc % :target -1) (:cache f)))
            negp (assoc fp :cache (mapv #(assoc % :target -1) (:cache fp)))
            gn (gla/backward m neg)
            gp (pure/backward m negp)]
        (doseq [k (keys gn)]
          (let [^doubles a (get gn k)]
            (dotimes [i (alength a)]
              (is (= 0.0 (aget a i))
                  (str "targetless grad not zero " k " " i)))))
        (compare-grads gn gp "all-targetless finite")))
    (testing "NaN and Inf readout weights propagate exactly through targetless path"
      (let [^doubles wo (get-in m [:params :Wo])]
        (aset wo 0 Double/NaN)
        (aset wo 5 Double/POSITIVE_INFINITY))
      (let [neg (assoc f :cache (mapv #(assoc % :target -1) (:cache f)))
            negp (assoc fp :cache (mapv #(assoc % :target -1) (:cache fp)))
            gn (gla/backward m neg)
            gp (pure/backward m negp)]
        (compare-grads gn gp "all-targetless non-finite")))))

(deftest backward-targetless-microbench
  (let [bench (fn [f warm n]
                (dotimes [_ warm] (f))
                (let [ts (double-array n)]
                  (dotimes [i n]
                    (let [t0 (System/nanoTime)]
                      (f)
                      (aset ts i (/ (double (- (System/nanoTime) t0)) 1000.0))))
                  (let [s (java.util.Arrays/copyOf ts (int n))]
                    (java.util.Arrays/sort s)
                    [(aget s 0) (aget s (quot n 2))])))
        m (gla/init-model {:vocab 512 :d-in 8 :d-k 4 :d-v 4 :seed 1 :conv-kernel 3})
        toks (vec (take 32 (cycle [1 2 3 4 5 6 7 8])))
        f (gla/forward m toks)
        neg (assoc f :cache (mapv #(assoc % :target -1) (:cache f)))
        [min-us med-us] (bench #(gla/backward m neg) 10 100)]
    (println (format "GLA backward all-target<0 T=32 V=512 min %.2f us med %.2f us"
                     (double min-us) (double med-us)))
    ;; baseline at HEAD: min ~94 us from T*V*dv zero multiplies; timing is
    ;; informational by default, gated with HOLON_PERF_ASSERT=1.
    (when (= "1" (System/getenv "HOLON_PERF_ASSERT"))
      (is (< min-us 80.0)
          (str "targetless backward min " min-us " us suggests per-step zero loop")))))

;; --- flat forward path / stream parity ---------------------------------------

(def ^:private bit-double-array-class (Class/forName "[D"))

(defn- bit-exact?
  "Recursive bit-exact equality over maps, vectors, and double arrays."
  [a b]
  (cond
    (and (instance? bit-double-array-class a)
         (instance? bit-double-array-class b))
    (let [^doubles aa a
          ^doubles bb b
          n (alength aa)]
      (and (= n (alength bb))
           (loop [i 0]
             (if (< i n)
               (if (= (Double/doubleToLongBits (aget aa i))
                      (Double/doubleToLongBits (aget bb i)))
                 (recur (inc i))
                 false)
               true))))
    (or (instance? bit-double-array-class a)
        (instance? bit-double-array-class b))
    false
    (and (map? a) (map? b))
    (and (= (set (keys a)) (set (keys b)))
         (every? (fn [k] (bit-exact? (get a k) (get b k))) (keys a)))
    (and (sequential? a) (sequential? b))
    (and (= (count a) (count b))
         (every? true? (map bit-exact? a b)))
    :else (= a b)))

(defn- reference-argmax ^long [^doubles p]
  (let [n (alength p)]
    (loop [i 0 bi 0 bv (- (Double/MAX_VALUE))]
      (if (< i n)
        (if (> (aget p i) bv)
          (recur (inc i) i (aget p i))
          (recur (inc i) bi bv))
        bi))))

(defn- reference-metrics [fwd]
  (let [preds (filter (fn [st] (>= (long (:target st)) 0)) (:cache fwd))
        n (count preds)
        correct (count (filter (fn [st]
                                 (= (reference-argmax ^doubles (:probs st))
                                    (long (:target st))))
                               preds))]
    {:n n
     :loss (if (pos? n) (/ (double (:loss fwd)) (double n)) 0.0)
     :correct correct
     :accuracy (if (pos? n) (/ (double correct) (double n)) 0.0)}))

(defn- reference-evaluate [model seqs]
  (let [res (mapv (fn [s] (reference-metrics (gla/forward model s))) seqs)
        total-n (reduce + (map :n res))
        total-loss (reduce + (map (fn [r] (* (:loss r) (:n r))) res))
        total-correct (reduce + (map :correct res))]
    {:loss (if (pos? total-n) (/ (double total-loss) (double total-n)) 0.0)
     :accuracy (if (pos? total-n) (/ (double total-correct) (double total-n)) 0.0)}))

(defn- reference-adam-step
  [model grads {:keys [lr beta1 beta2 eps weight-decay]
                :or {lr 0.05 beta1 0.9 beta2 0.999 eps 1e-8 weight-decay 0.0}}]
  (let [t (inc (long (:step model)))
        b1 (double beta1)
        b2 (double beta2)
        b1t (- 1.0 (Math/pow b1 t))
        b2t (- 1.0 (Math/pow b2 t))
        lr (double lr)
        wd (double weight-decay)
        eps (double eps)
        decay-keys #{:E :conv-k :Wq :Wk :Wv :Wg :Wz :Wr :Wo :Wup :Wgate :Wdown
                     :Wqa :Wka :Wva}]
    (doseq [k (keys (:params model))]
      (let [^doubles p (get (:params model) k)
            ^doubles gr (get grads k)
            ^doubles m (get-in (:opt model) [k :m])
            ^doubles v (get-in (:opt model) [k :v])
            n (alength p)
            decay? (contains? decay-keys k)]
        (dotimes [i n]
          (let [g (aget gr i)
                mi (+ (* b1 (aget m i)) (* (- 1.0 b1) g))
                vi (+ (* b2 (aget v i)) (* (- 1.0 b2) g g))]
            (aset m i mi)
            (aset v i vi)
            (let [mh (/ mi b1t)
                  vh (/ vi b2t)
                  p1 (- (aget p i) (* lr (/ mh (+ (Math/sqrt vh) eps))))]
              (aset p i (if (and decay? (pos? wd))
                          (* p1 (- 1.0 (* lr wd)))
                          p1)))))))
    (assoc model :step t)))

(defn- reference-train-step [model tokens opts]
  (let [fwd (gla/forward model tokens)
        grads (gla/backward model fwd)
        model (reference-adam-step model grads opts)
        m (reference-metrics fwd)]
    {:model model :loss (:loss m) :accuracy (:accuracy m)}))

(deftest flat-path-metrics-match-materialized-forward-exactly
  (let [configs [{:vocab 6 :d-in 4 :d-k 3 :d-v 2 :seed 9 :conv-kernel 3}
                 {:vocab 6 :d-in 4 :d-k 3 :d-v 2 :seed 9 :conv-kernel 4 :d-ff 4}
                 {:vocab 6 :d-in 4 :d-k 3 :d-v 2 :seed 9 :conv-kernel 2
                  :d-ff 4 :swa-window 4 :d-swa 3}]
        seqs [[1 2 0 4 5 3] [0 1] [3]]]
    (doseq [spec configs
            :let [m (gla/init-model spec)]]
      (testing (str "config " spec)
        (doseq [tokens seqs]
          (let [fwd (gla/forward m tokens)
                ref (reference-metrics fwd)
                scored (gla/score-stream m tokens)]
            (is (= (:n ref) (:n scored)))
            (is (bit-exact? (:loss ref) (:loss scored)))
            (is (= (:correct ref) (:correct scored)))
            (is (bit-exact? (:accuracy ref) (:accuracy scored)))
            (is (bit-exact? (:bpb scored) (/ (:loss ref) (Math/log 2.0))))
            (when (seq tokens)
              (is (bit-exact? ^doubles (:probs (peek (:cache fwd)))
                              (gla/next-probs m tokens)))
              (when (> (count tokens) 1)
                (is (bit-exact? ^doubles
                                (:probs (peek (:cache (gla/forward m (vec (butlast tokens))))))
                                (gla/next-probs m (vec (butlast tokens)))))))))
        (is (bit-exact? (reference-evaluate m seqs) (gla/evaluate m seqs)))
        (is (bit-exact? (reference-evaluate m []) (gla/evaluate m [])))
        (is (bit-exact? (reference-evaluate m [[]]) (gla/evaluate m [[]])))
        (testing "single-token and empty sequences score as zero-prediction"
          (let [one (gla/score-stream m [2])
                empty (gla/score-stream m [])]
            (is (= 0 (:n one) (:n empty)))
            (is (= 0.0 (:loss one) (:loss empty)))
            (is (= 0.0 (:accuracy one) (:accuracy empty)))
            (is (= 0.0 (:bpb empty)))))))))

(deftest flat-train-step-matches-materialized-reference-exactly
  (doseq [spec [{:vocab 5 :d-in 4 :d-k 3 :d-v 2 :seed 3 :conv-kernel 4}
                {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :seed 3 :conv-kernel 4 :d-ff 4}
                {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :seed 3 :conv-kernel 3
                 :d-ff 4 :swa-window 4 :d-swa 3}]]
    (let [opts {:lr 0.03 :weight-decay 0.01}
          token-seqs [[1 2 0 4] [3] [0 1 2 0]]]
      (doseq [toks token-seqs]
        (let [m-flat (gla/init-model spec)
              m-ref (gla/init-model spec)
              r-flat (gla/train-step! m-flat toks opts)
              r-ref (reference-train-step m-ref toks opts)]
          (is (bit-exact? (:loss r-flat) (:loss r-ref))
              (str spec " " toks " loss"))
          (is (bit-exact? (:accuracy r-flat) (:accuracy r-ref))
              (str spec " " toks " accuracy"))
          (is (= (:step (:model r-flat)) (:step (:model r-ref))))
          (is (bit-exact? (:params (:model r-flat)) (:params (:model r-ref)))
              (str spec " " toks " params"))
          (is (bit-exact? (:opt (:model r-flat)) (:opt (:model r-ref)))
              (str spec " " toks " opt"))))
      (testing "second consecutive step stays exact"
        (let [m-flat (gla/init-model spec)
              m-ref (gla/init-model spec)
              _ (gla/train-step! m-flat [1 2 0 4] opts)
              _ (reference-train-step m-ref [1 2 0 4] opts)
              a (gla/train-step! m-flat [4 0 2 1] opts)
              b (reference-train-step m-ref [4 0 2 1] opts)]
          (is (bit-exact? (:loss a) (:loss b)))
          (is (bit-exact? (:accuracy a) (:accuracy b)))
          (is (bit-exact? (:params (:model a)) (:params (:model b)))))))))

(deftest stream-advance-branch-reuse-snapshot-and-legacy-parity
  (let [configs [{:vocab 7 :d-in 3 :d-k 2 :d-v 2 :seed 5 :conv-kernel 3}
                 {:vocab 7 :d-in 3 :d-k 2 :d-v 2 :seed 5 :conv-kernel 3
                  :d-ff 4 :swa-window 4 :d-swa 2}]]
    (doseq [spec configs
            :let [m (gla/init-model spec)
                  W (long (or (:swa-window spec) 0))
                  dswa (long (or (:d-swa spec) (:d-v spec)))
                  tokens [0 1 2 3 4 1 0 2 5 3 4 2]
                  adv (fn [st ^long tok] (gla/stream-advance m st tok))]]
      (testing (str "config " spec)
        (let [st0 (gla/init-stream-state m)
              snap0 (gla/snapshot-stream-state st0)
              tok0 (long (nth tokens 0))
              a1 (adv st0 tok0)
              b1 (adv st0 tok0)]
          (is (bit-exact? a1 b1) "same input state reused gives identical state")
          (is (bit-exact? st0 (gla/restore-stream-state snap0))
              "reusing an input state does not mutate its arrays")
          (let [a2 (adv a1 (long (nth tokens 1)))
                b2 (adv b1 (long (nth tokens 1)))
                fresh2 (reduce (fn [st t] (adv st (long t))) st0 (take 2 tokens))]
            (is (bit-exact? a2 b2) "branching from same parent")
            (is (bit-exact? a2 fresh2) "branch equals fresh prefix"))
          (let [mid (reduce (fn [st t] (adv st (long t))) st0 (take 5 tokens))
                deep (reduce (fn [st t] (adv st (long t))) st0 (take 8 tokens))
                from-mid (reduce (fn [st t] (adv st (long t))) mid (drop 5 (take 8 tokens)))
                snap-mid (gla/snapshot-stream-state mid)
                restored (gla/restore-stream-state snap-mid)
                from-restored (reduce (fn [st t] (adv st (long t)))
                                      restored (drop 5 (take 8 tokens)))]
            (is (bit-exact? deep from-mid))
            (is (bit-exact? deep from-restored)
                "restored state without workspace matches live continuation")
            (is (bit-exact? mid (gla/restore-stream-state snap-mid))
                "snapshot mid-state is unchanged after continuations")
            (testing "branch after deep workspace advancement rebuilds ring exactly"
              (let [branch (adv mid (long (nth tokens 5)))
                    branch2 (adv (gla/restore-stream-state snap-mid)
                                 (long (nth tokens 5)))]
                (is (bit-exact? branch branch2)))))
          (testing "minimal state map parity"
            (let [full (adv st0 tok0)
                  minimal (select-keys st0 [:S :recent :probs])
                  from-min (adv minimal tok0)]
              (is (bit-exact? (:probs full) (:probs from-min)))
              (is (bit-exact? (:S full) (:S from-min)))
              (is (= (:recent full) (:recent from-min)))
              (when (pos? W)
                (is (= (:swa-n full) (:swa-n from-min)))
                (is (bit-exact? (:swa-k full) (:swa-k from-min)))
                (is (bit-exact? (:swa-v full) (:swa-v from-min))))))
          (testing "legacy flat SWA ring state still advances exactly"
            (when (pos? W)
              (let [mid (reduce (fn [st t] (adv st (long t))) st0 (take 3 tokens))
                    ^doubles fk (double-array (* W dswa))
                    ^doubles fv (double-array (* W (long (:d-v spec))))
                    dv (long (:d-v spec))
                    _ (dotimes [s W]
                        (System/arraycopy ^doubles (nth (:swa-k mid) s)
                                          0 fk (* s dswa) dswa)
                        (System/arraycopy ^doubles (nth (:swa-v mid) s)
                                          0 fv (* s dv) dv))
                    legacy (assoc (select-keys mid [:S :recent :probs :swa-n])
                                  :swa-k fk :swa-v fv)
                    next-tok (long (nth tokens 3))
                    row-next (adv mid next-tok)
                    legacy-next (adv legacy next-tok)]
                (is (bit-exact? row-next legacy-next))))))))))

(deftest stream-advance-workspace-is-thread-safe
  (doseq [spec [{:vocab 7 :d-in 3 :d-k 2 :d-v 2 :seed 5 :conv-kernel 3}
                {:vocab 7 :d-in 3 :d-k 2 :d-v 2 :seed 5 :conv-kernel 3
                 :d-ff 4 :swa-window 4 :d-swa 2}]]
    (let [m (gla/init-model spec)
          st0 (gla/init-stream-state m)
          V (long (:vocab spec))
          tokens (vec (for [i (range 16)] (mod (+ (* 3 i) 1) V)))
          branches (vec (for [shift (range 8)]
                          (mapv #(mod (+ (long %) shift) V) tokens)))
          expected (mapv (fn [ts]
                           (reduce (fn [st tok]
                                     (gla/stream-advance m st (long tok)))
                                   (gla/restore-stream-state
                                    (gla/snapshot-stream-state st0))
                                   ts))
                         branches)
          got (mapv deref
                    (for [ts branches]
                      (future
                        (reduce (fn [st tok]
                                  (gla/stream-advance m st (long tok)))
                                st0 ts))))]
      (dotimes [i (count branches)]
        (is (bit-exact? (nth got i) (nth expected i))
            (str "concurrent workspace branch " i))))))

(deftest stream-advance-non-swa-dummies-are-empty
  (let [m (gla/init-model {:vocab 5 :d-in 3 :d-k 2 :d-v 2
                           :seed 4 :conv-kernel 2})
        st0 (gla/init-stream-state m)
        st1 (gla/stream-advance m st0 1)
        holder (::gla/workspace (meta st1))
        ws (when holder @holder)
        dummies (:swa-dummies ws)]
    (is (some? ws))
    (doseq [k [:Wqa :Wka :Wva]]
      (is (= 0 (alength ^doubles (get dummies k)))
          (str "non-SWA dummy " k " uses the shared empty array")))
    (let [st2 (gla/stream-advance
               m (gla/restore-stream-state (gla/snapshot-stream-state st0)) 1)]
      (is (bit-exact? (:probs st1) (:probs st2))))))

(deftest workspace-without-swa-uses-shared-empty-dummies
  (let [ws (#'gla/new-workspace 4 3 2 2 0 0 3)
        d (:swa-dummies ws)]
    (is (zero? (alength ^doubles (:ring-k d))))
    (is (zero? (alength ^doubles (:ring-v d))))
    (is (zero? (alength ^doubles (:b_lag d))))
    (is (identical? (:ring-k d) (:ring-v d)))
    (is (identical? (:ring-k d) (:b_lag d))))
  (let [ws (#'gla/new-workspace 4 3 2 2 0 2 3)]
    (is (= (* 2 2) (alength ^doubles (:ring-k ws))))
    (is (= (* 2 2) (alength ^doubles (:ring-v ws))))
    (is (some? (:swa-dummies ws)))))
