(ns holon.columns.recall-test
  (:require [clojure.test :refer [deftest is testing]]
            [holon.arrays :as arrays]
            [holon.columns.connections :as conn]
            [holon.rng :as rng]))

(def ^:private bits 400)

(defn- sample [r n k]
  (loop [s (sorted-set)] (if (= k (count s)) (vec s) (recur (conj s (rng/next-int! r n))))))

(defn- brute-force
  "Compare the cue with every stored pattern, one by one. `patterns` maps a
  segment to its {input permanence}."
  [patterns cue perm threshold]
  (let [cue (set cue)]
    (into (sorted-map)
          (keep (fn [[seg synapses]]
                  (let [n (count (filter (fn [[b p]] (and (cue b) (>= p perm))) synapses))]
                    (when (>= n threshold) [seg n]))))
          patterns)))

(defn- recalled [c scratch cue perm threshold]
  (let [{:keys [segments overlaps]}
        (conn/recall c (vswap! scratch #(conn/recall-scratch c %)) (long-array cue) perm threshold)]
    (is (= (vec segments) (vec (sort (vec segments)))))
    (zipmap (vec segments) (vec overlaps))))

(defn- store [r c patterns n]
  (loop [c c patterns patterns left n]
    (if (zero? left)
      [c patterns]
      (let [[c ids] (conn/create-segments c [(rng/next-int! r 50)])
            seg (aget ^longs ids 0)
            on (sample r bits 20)
            perms (mapv (fn [_] (if (zero? (rng/next-int! r 3)) 0.25 0.75)) on)]
        (recur (conn/add-synapses c seg on perms)
               (assoc patterns seg (zipmap on perms)) (dec left))))))

(deftest recall-finds-exactly-what-comparing-with-every-pattern-finds
  (doseq [seed (range 5)]
    (let [r (rng/make-rng seed)
          scratch (volatile! nil)
          check (fn [what c patterns]
                  (testing what
                    (dotimes [_ 20]
                      (let [seg (nth (vec (keys patterns)) (rng/next-int! r (count patterns)))
                            cue (into (set (take (rng/next-int! r 21) (keys (patterns seg))))
                                      (sample r bits (rng/next-int! r 30)))]
                        (doseq [perm [0.0 0.5] threshold [1 4 10]]
                          (is (= (brute-force patterns cue perm threshold)
                                 (recalled c scratch (sort cue) perm threshold))))))))
          [c patterns] (store r (conn/empty-connections 50 bits) {} 60)
          _ (check "stored" c patterns)
          ;; learning: raise the active synapses of ten segments, lower the rest
          segs (vec (take 10 (keys patterns)))
          active (sample r bits 100)
          c (conn/adjust-synapses c (long-array segs) (long-array active) 0.25 -0.25)
          moved (fn [syn] (into {} (keep (fn [[b p]]
                                           (let [p (if ((set active) b) (min 1.0 (+ p 0.25)) (- p 0.25))]
                                             (when (pos? p) [b p])))) syn))
          patterns (reduce #(update %1 %2 moved) patterns segs)
          _ (check "learned" c patterns)
          gone (vec (take 15 (drop 5 (keys patterns))))
          c (reduce conn/destroy-segment c gone)
          patterns (reduce dissoc patterns gone)
          _ (check "forgotten" c patterns)
          [c patterns] (store r c patterns 200)]
      (check "slots reused and grown" c patterns)
      (check "restored from a copy" (arrays/clone-value c) patterns))))

(deftest recall-agrees-with-activity
  (let [r (rng/make-rng 9)
        [c _] (store r (conn/empty-connections 50 bits) {} 300)
        cue (sample r bits 60)
        dense ^longs (:connected (conn/activity c (long-array cue) 0.5))]
    (is (= (into {} (filter (fn [[_ n]] (>= n 3))) (map-indexed vector (vec dense)))
           (recalled c (volatile! nil) cue 0.5 3)))))

(deftest work-follows-the-matches-not-the-memory-size
  (let [work (fn [stored]
               (let [r (rng/make-rng 3)
                     width 200000
                     ;; one pattern in its own bits, the others elsewhere
                     c (reduce (fn [c i]
                                 (let [[c ids] (conn/create-segments c [0])]
                                   (conn/add-synapses
                                    c (aget ^longs ids 0)
                                    (if (zero? i) (range 20) (map #(+ 20 %) (sample r (- width 20) 20)))
                                    (repeat 20 0.75))))
                               (conn/empty-connections 1 width) (range stored))]
                 (select-keys (conn/recall c (conn/recall-scratch c)
                                           (long-array (range 20)) 0.5 10)
                              [:touched :walked])))]
    (is (= {:touched 1 :walked 20} (work 100) (work 1000) (work 10000)))))

(deftest nothing-matches-an-empty-memory-or-cue
  (let [c (conn/empty-connections 50 bits) s (volatile! nil)]
    (is (= {} (recalled c s [1 2 3] 0.5 1)))
    (is (= {} (recalled (first (store (rng/make-rng 1) c {} 5)) s [] 0.5 1)))
    (is (thrown? Exception (conn/recall c (conn/recall-scratch c) (long-array [1]) 0.5 0)))
    (is (thrown? Exception
                 (conn/recall (first (conn/create-segments c [0]))
                              {:counts (long-array 0) :touched (long-array 0)}
                              (long-array [1]) 0.5 1))
        "working space made for a smaller memory")))
