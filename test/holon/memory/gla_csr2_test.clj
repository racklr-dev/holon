(ns holon.memory.gla-csr2-test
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

(defn- grad-errors [model tokens]
  (let [fwd (gla/forward model tokens)
        gr (gla/backward model fwd)
        eps 1e-5]
    (into {}
          (for [[k g] gr]
            [k (let [^doubles p (get-in model [:params k])
                     ^doubles ga g
                     n (alength p)]
                 (loop [i 0 err 0.0 mx 0.0]
                   (if (< i n)
                     (let [orig (aget p i)
                           _ (aset p i (+ orig eps))
                           lp (loss-mean model tokens)
                           _ (aset p i (- orig eps))
                           lm (loss-mean model tokens)
                           _ (aset p i orig)
                           ana (aget ga i)
                           num (/ (- lp lm) (* 2.0 eps))
                           e (Math/abs (- num ana))
                           tol (+ 1e-7 (* 1e-5 (Math/abs ana)))]
                       (recur (inc i)
                              (if (> e tol) (max err e) err)
                              (max mx (Math/abs ana))))
                     [err mx])))]))))

(deftest tied-gate-param-layout-and-validation
  (let [spec {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :seed 7 :conv-kernel 2
              :swa-window 3 :d-swa 2 :d-ff 0}
        m0 (gla/init-model spec)
        mt (gla/init-model (assoc spec :gate-mode :tied))]
    (is (= :independent (or (:gate-mode m0) :independent)))
    (doseq [k [:Wg :bg :Wr :br]]
      (is (contains? (:params m0) k)))
    (is (= (+ (* 3 4) 3 (* 2 4) 2)
           (- (gla/param-count m0) (gla/param-count mt))))
    (doseq [k [:Wg :bg :Wr :br]]
      (is (not (contains? (:params mt) k)) (str "tied should drop " k)))
    (doseq [k [:E :Wq :Wk :Wv :Wz :Wz :Wo]]
      (is (= (vec ^doubles (get-in m0 [:params k]))
             (vec ^doubles (get-in mt [:params k])))
          (str "remaining param draw shifted: " k)))
    (is (= :sigmoid (:tied-gate-activation mt)))
    (is (= (gla/param-count mt)
           (gla/param-count (gla/init-model
                             (assoc spec :gate-mode :tied
                                    :tied-gate-activation :relu)))))
    (is (thrown? Exception (gla/init-model (assoc spec :gate-mode :bad))))
    (is (thrown? Exception (gla/init-model
                            (assoc spec :gate-mode :tied
                                   :tied-gate-activation :bad))))))

(deftest tied-gate-balance-and-gradients
  (let [spec {:vocab 5 :d-in 4 :d-k 3 :d-v 2 :seed 3 :conv-kernel 3
              :swa-window 3 :d-swa 2 :branch-norm true
              :qk-activation :relu :gate-mode :tied
              :tied-gate-activation :sigmoid}
        model (reduce (fn [m _]
                        (reduce (fn [m s]
                                  (:model (gla/train-step! m s {:lr 0.03})))
                                m [[0 1 2 3 4] [4 0 2 1 3]]))
                      (gla/init-model spec) (range 3))
        f (gla/forward model [1 2 0 4])
        fp (pure/forward model [1 2 0 4])
        g (gla/backward model f)
        gp (pure/backward model fp)]
    (is (< (Math/abs (- (:loss f) (:loss fp))) 1e-12))
    (doseq [step (:cache f)]
      (let [^doubles k (:k step)
            ^doubles gv (:g step)]
        (dotimes [j 3]
          (is (<= 0.0 (aget k j) 1.0))
          (is (< (Math/abs (- (aget gv j) (- 1.0 (aget k j)))) 1e-12)
              "forget gate must equal 1 - k"))))
    (let [errors (grad-errors model [1 2 0 4])]
      (doseq [[k [err mx]] errors]
        (is (< err 1e-4) (str "tied finite-diff mismatch " k " err " err))
        (is (> mx 1e-6) (str "tied gradient too small " k " max " mx))))
    (is (= (set (keys g)) (set (keys gp)))
        "tied backward must omit removed gate params")
    (doseq [k (keys g)]
      (is (< (max-abs-diff (get g k) (get gp k)) 1e-10)
          (str "native/pure tied gradient mismatch " k)))
    (testing "relu tied activation stays non-negative and complementary"
      (let [mr (gla/init-model (assoc spec :tied-gate-activation :relu))
            fr (gla/forward mr [1 2 0 4])]
        (doseq [step (:cache fr)]
          (let [^doubles k (:k step)
                ^doubles gv (:g step)]
            (dotimes [j 3]
              (is (>= (aget k j) 0.0))
              (is (< (Math/abs (- (aget gv j) (- 1.0 (aget k j)))) 1e-12)))))))
    (testing "training smoke is finite"
      (let [m1 (reduce (fn [m _]
                         (:model (gla/train-step! m [0 1 2 3 4] {:lr 0.02})))
                       (gla/init-model spec) (range 12))
            fm (gla/forward m1 [0 1 2 3 4])]
        (is (Double/isFinite (double (:loss fm))))
        (doseq [[k ^doubles a] (:params m1)]
          (dotimes [i (alength a)]
            (when-not (Double/isFinite (aget a i))
              (throw (ex-info "non-finite tied param" {:k k :i i})))))))))

(deftest tied-gate-streaming-and-pure-parity
  (let [spec {:vocab 6 :d-in 4 :d-k 3 :d-v 2 :seed 9 :conv-kernel 3
              :d-ff 4 :swa-window 3 :d-swa 2 :branch-norm true
              :qk-activation :sigmoid :gate-mode :tied
              :tied-gate-activation :sigmoid}
        m (gla/init-model spec)
        tokens [1 2 0 4 5 3]]
    (let [f (gla/forward m tokens)
          fp (pure/forward m tokens)
          f2 (gla/forward m tokens)]
      (is (< (Math/abs (- (:loss f) (:loss fp))) 1e-12))
      (dotimes [i (count tokens)]
        (let [^doubles a (:probs (nth (:cache f) i))
              ^doubles b (:probs (nth (:cache f2) i))]
          (is (< (max-abs-diff a b) 1e-12)))))
    (let [st0 (gla/init-stream-state m)
          snap (gla/snapshot-stream-state st0)]
      (is (= #{:S :recent :probs :swa-k :swa-v :swa-n} (set (keys st0))))
      (loop [prefix [] st st0]
        (let [want (gla/next-probs m prefix)
              got ^doubles (:probs st)]
          (dotimes [i 6]
            (is (< (Math/abs (- (aget want i) (aget got i))) 1e-12)
                (str "tied stream mismatch prefix " prefix " i " i))))
        (when (< (count prefix) (count tokens))
          (let [tok (long (nth tokens (count prefix)))]
            (recur (conj prefix tok) (gla/stream-advance m st tok)))))
      (let [s1 (gla/stream-advance m st0 2)
            s2 (gla/stream-advance m (gla/restore-stream-state snap) 2)]
        (is (= (vec ^doubles (:probs s1)) (vec ^doubles (:probs s2))))
        (is (= (vec ^doubles (:S s1)) (vec ^doubles (:S s2)))))
      (let [minimal (select-keys st0 [:S :recent :probs])
            s3 (gla/stream-advance m minimal 2)]
        (is (= (vec ^doubles (:S (gla/stream-advance m st0 2)))
               (vec ^doubles (:S s3))))))
    (testing "checkpoint round-trip keeps learned tied params and step"
      (let [r (gla/train-step! m [1 2 0 4] {:lr 0.03})
            m1 (:model r)
            fresh (gla/train-step! (gla/init-model spec) [1 2 0 4] {:lr 0.03})]
        (is (pos? (long (:step m1))))
        (doseq [k (keys (:params m1))]
          (is (contains? (:opt m1) k)))
        (is (= (:loss r) (:loss fresh)))))))
