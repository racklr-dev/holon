(ns holon.memory.gla-csr1-test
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

(deftest branch-norm-params-default-off-and-validation
  (let [base {:vocab 4 :d-in 4 :d-k 2 :d-v 2 :seed 7 :conv-kernel 2}
        m0 (gla/init-model base)
        m-f (gla/init-model (assoc base :branch-norm false :qk-activation :none))
        m-n (gla/init-model (assoc base :branch-norm true))
        m-s (gla/init-model (assoc base :branch-norm true :swa-window 3 :d-swa 2))]
    (is (= (gla/param-count m0) (gla/param-count m-f)))
    (is (= (set (keys (:params m0))) (set (keys (:params m-f)))))
    (is (= (:loss (gla/forward m0 [0 1 2])) (:loss (gla/forward m-f [0 1 2]))))
    (is (not (contains? (:params m-n) :norm-swa-g))
        "linear-only norm should not add an unused SWA gain")
    (is (= (+ 2 (gla/param-count m0)) (gla/param-count m-n)))
    (is (= [1.0 1.0] (vec ^doubles (get-in m-n [:params :norm-gla-g]))))
    (is (= (+ 4 (gla/param-count m0)) (- (gla/param-count m-s)
                                         (- (gla/param-count (gla/init-model (assoc base :swa-window 3 :d-swa 2)))
                                            (gla/param-count m0)))))
    (is (= [1.0 1.0] (vec ^doubles (get-in m-s [:params :norm-swa-g]))))
    (is (= (gla/param-count m0)
           (gla/param-count (gla/init-model (assoc base :qk-activation :relu)))))
    (is (= (gla/param-count m0)
           (gla/param-count (gla/init-model (assoc base :qk-activation :sigmoid)))))
    (is (thrown? Exception (gla/init-model (assoc base :qk-activation :tanh))))
    (is (thrown? Exception (gla/init-model (assoc base :qk-activation "relu"))))))

(deftest qk-activation-is-non-negative-and-streams
  (doseq [mode [:relu :sigmoid]]
    (testing (str "qk " mode)
      (let [m (gla/init-model {:vocab 6 :d-in 4 :d-k 3 :d-v 2 :seed 4
                               :conv-kernel 3 :d-ff 0 :swa-window 3 :d-swa 2
                               :branch-norm true :qk-activation mode})
            tokens [1 2 0 4 5 3]]
        (let [f (gla/forward m tokens)]
          (doseq [step (:cache f)]
            (let [^doubles q (:q step)
                  ^doubles k (:k step)]
              (dotimes [j 3]
                (is (>= (aget q j) 0.0) (str mode " q " j))
                (is (>= (aget k j) 0.0) (str mode " k " j))
                (when (= mode :sigmoid)
                  (is (<= (aget q j) 1.0))
                  (is (<= (aget k j) 1.0)))))))
        (let [st0 (gla/init-stream-state m)]
          (loop [prefix [] st st0]
            (let [want (gla/next-probs m prefix)
                  got ^doubles (:probs st)]
              (dotimes [i 6]
                (is (< (Math/abs (- (aget want i) (aget got i))) 1e-12))))
            (when (< (count prefix) (count tokens))
              (let [tok (long (nth tokens (count prefix)))]
                (recur (conj prefix tok) (gla/stream-advance m st tok))))))))))

(deftest branch-norm-gradients-pure-parity-and-streaming
  (let [spec {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :seed 3 :conv-kernel 3
              :swa-window 3 :d-swa 2 :d-ff 0
              :branch-norm true :qk-activation :sigmoid}
        model (reduce (fn [m _]
                        (reduce (fn [m s]
                                  (:model (gla/train-step! m s {:lr 0.03})))
                                m [[0 1 2 3 4] [4 0 2 1 3]]))
                      (gla/init-model spec) (range 4))
        errors (grad-max-errors model [1 2 0 4])]
    (doseq [[k [err max-g]] errors]
      (is (< err 1e-4) (str "finite-difference mismatch " k " err " err))
      (is (> max-g 1e-6) (str "gradient too small " k " max " max-g)))
    (is (contains? errors :norm-gla-g))
    (is (contains? errors :norm-swa-g))
    (let [f (gla/forward model [1 2 0 4])
          fp (pure/forward model [1 2 0 4])
          g (gla/backward model f)
          gp (pure/backward model fp)]
      (is (< (Math/abs (- (:loss f) (:loss fp))) 1e-12))
      (is (= (set (keys g)) (set (keys gp))))
      (doseq [k (keys g)]
        (is (< (max-abs-diff (get g k) (get gp k)) 1e-10)
            (str "native/pure grad differs " k))))
    (let [tokens [1 2 0 4 3 2]
          st0 (gla/init-stream-state model)
          snap (gla/snapshot-stream-state st0)]
      (loop [prefix [] st st0]
        (let [want (gla/next-probs model prefix)
              got ^doubles (:probs st)]
          (dotimes [i 5]
            (is (< (Math/abs (- (aget want i) (aget got i))) 1e-12))))
        (when (< (count prefix) (count tokens))
          (let [tok (long (nth tokens (count prefix)))]
            (recur (conj prefix tok) (gla/stream-advance model st tok)))))
      (let [s1 (gla/stream-advance model st0 1)
            s2 (gla/stream-advance model (gla/restore-stream-state snap) 1)]
        (is (= (vec ^doubles (:probs s1)) (vec ^doubles (:probs s2))))
        (is (= (vec ^doubles (:S s1)) (vec ^doubles (:S s2))))))
    (testing "linear-only branch norm path also matches pure and streams"
      (let [m (gla/init-model (assoc spec :swa-window 0 :d-swa 2))
            f (gla/forward m [1 2 0 4])
            fp (pure/forward m [1 2 0 4])]
        (is (< (Math/abs (- (:loss f) (:loss fp))) 1e-12))
        (is (contains? (:params m) :norm-gla-g))
        (is (not (contains? (:params m) :norm-swa-g)))
        (is (< (max-abs-diff (:probs (peek (:cache f)))
                             (gla/next-probs m [1 2 0 4]))
               1e-12))))))

(deftest branch-norm-is-separate-and-scale-tolerant
  (let [spec {:vocab 4 :d-in 3 :d-k 2 :d-v 2 :seed 5 :conv-kernel 1
              :swa-window 3 :d-swa 2 :branch-norm true}
        m (gla/init-model spec)
        toks [0 1 2 3 0 1]
        params (:params m)
        ^doubles Wva (:Wva params)
        _ (dotimes [i (alength Wva)] (aset Wva i 2.0))
        f1 (gla/forward m toks)
        _ (dotimes [i (alength Wva)] (aset Wva i (* 7.0 (aget Wva i))))
        f2 (gla/forward m toks)
        opre1 ^doubles (:o-pre (peek (:cache f1)))
        opre2 ^doubles (:o-pre (peek (:cache f2)))]
    ;; scaling only the SWA value projection leaves the RMS-normalized SWA
    ;; branch (and the separate linear branch) unchanged up to rms epsilon.
    (dotimes [l 2]
      (is (< (Math/abs (- (aget opre1 l) (aget opre2 l))) 1e-3)
          (str "separate branch norm scale drift " l)))))
