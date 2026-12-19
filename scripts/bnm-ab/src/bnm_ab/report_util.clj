(ns bnm-ab.report-util
  "Shared reporting/statistics helpers for the bnm-ab scripts."
  (:require [clojure.edn :as edn]
            [clojure.string :as str]))

(defn mean [xs]
  (if (seq xs) (/ (reduce + (map double xs)) (double (count xs))) 0.0))

(defn sd [xs]
  (let [n (count xs)]
    (if (< n 2)
      0.0
      (let [m (mean xs)
            v (/ (reduce + (map #(let [d (- (double %) m)] (* d d)) xs))
                 (double (dec n)))]
        (Math/sqrt v)))))

(defn fmt [x & [digits]]
  (let [d (or digits 4)
        scale (Math/pow 10.0 d)
        v (double x)]
    (format (str "%." (int d) "f") (/ (Math/round (* v scale)) scale))))

(defn load-result [path]
  (let [lines (str/split-lines (slurp path))
        [before after] (split-with #(not= "===RESULT===" %) lines)
        line (if (seq after)
               (second after)
               (first (remove str/blank? lines)))]
    (edn/read-string line)))

(defn quantile-of ^double [^doubles arr ^double p]
  (let [s (java.util.Arrays/copyOf arr (alength arr))
        _ (java.util.Arrays/sort s)
        n (alength s)
        i (max 0 (min (dec n) (long (Math/floor (* p (dec n))))))]
    (aget s i)))

(defn period-series [bins ids period-bins C]
  (let [nper (quot (count bins) (long period-bins))]
    (into {}
          (for [id ids
                c (range C)
                :let [vals
                      (vec
                       (for [k (range nper)]
                         (loop [j 0 s 0.0]
                           (if (< j (long period-bins))
                             (let [b (nth bins (+ (* (long k) (long period-bins)) j))
                                   ^doubles arr (get b id)]
                               (recur (inc j) (+ s (aget arr c))))
                             s))))]]
            [[id c] vals]))))

(defn add-actual
  "Accumulate a bin map of column vectors/arrays into per-id double arrays of
  width C."
  [actual bin C]
  (let [dcls (Class/forName "[D"])]
    (reduce-kv
     (fn [acc id arr]
       (let [prev (or (get acc id) (double-array C))]
         (dotimes [c C]
           (aset prev c (+ (aget prev c)
                           (if (instance? dcls arr) (aget ^doubles arr c)
                               (double (nth arr c 0.0))))))
         (assoc acc id prev)))
     actual bin)))
