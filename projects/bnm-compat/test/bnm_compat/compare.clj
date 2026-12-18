(ns bnm-compat.compare
  "Recursive comparison of EDN parity artifacts with a relative float
  tolerance for Monte Carlo / aggregation fields."
  (:require [clojure.set :as set]))

(defn- num? [x] (number? x))

(defn- close? [a b tol]
  (let [fa (double a) fb (double b)
        scale (max 1.0 (Math/abs fa) (Math/abs fb))]
    (<= (Math/abs (- fa fb)) (* (double tol) scale))))

(defn- diff* [expected actual path tol acc]
  (cond
    (and (num? expected) (num? actual))
    (if (close? expected actual tol)
      acc
      (conj acc {:path (vec path) :kind :number
                 :expected expected :actual actual
                 :diff (Math/abs (- (double expected) (double actual)))}))
    (map? expected)
    (if (map? actual)
      (let [ek (set (keys expected))
            ak (set (keys actual))
            missing (set/difference ek ak)
            extra (set/difference ak ek)
            acc (if (seq missing)
                  (conj acc {:path (vec path) :kind :missing-keys :expected (vec (sort-by str missing))})
                  acc)
            acc (if (seq extra)
                  (conj acc {:path (vec path) :kind :extra-keys :actual (vec (sort-by str extra))})
                  acc)]
        (reduce (fn [acc k]
                  (diff* (get expected k) (get actual k) (conj path k) tol acc))
                acc
                (filter #(contains? ak %) ek)))
      (conj acc {:path (vec path) :kind :type :expected :map :actual (type actual)}))
    (sequential? expected)
    (if (sequential? actual)
      (if (not= (count expected) (count actual))
        (conj acc {:path (vec path) :kind :count :expected (count expected) :actual (count actual)})
        (reduce (fn [acc i]
                  (diff* (nth expected i) (nth actual i) (conj path i) tol acc))
                acc
                (range (count expected))))
      (conj acc {:path (vec path) :kind :type :expected :sequential :actual (type actual)}))
    (= expected actual)
    acc
    (and (num? expected) (num? actual))
    (if (close? expected actual tol) acc
        (conj acc {:path (vec path) :kind :number :expected expected :actual actual}))
    :else
    (conj acc {:path (vec path) :kind :value :expected expected :actual actual})))

(defn diff
  ([expected actual] (diff expected actual 1e-9))
  ([expected actual tol]
   (vec (diff* expected actual [] tol []))))

(defn max-number-diff [expected actual]
  (->> (diff expected actual 0.0)
       (filter #(= :number (:kind %)))
       (map :diff)
       (reduce max 0.0)))

(defn assert-close!
  ([expected actual] (assert-close! expected actual 1e-9))
  ([expected actual tol]
   (let [d (diff expected actual tol)]
     (when (seq d)
       (throw (ex-info (str "artifact mismatch: " (count d) " differences")
                       {:count (count d)
                        :first-diffs (vec (take 12 d))}))))))
