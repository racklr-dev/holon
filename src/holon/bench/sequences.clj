(ns holon.bench.sequences
  "High-order sequence benchmark from htmresearch's
  projects/sequence_learning/sequence_simulations.py (Numenta, AGPL-3.0) and
  the artificial tasks in Cui, Ahmad & Hawkins (2016).

  The stream alternates random (unpredictable) vectors with high-order
  sequences of letters encoded as contiguous blocks of `w` active bits in
  2048 columns. After `switchover` iterations the set of sequences changes
  (the paper swaps the endings), testing continuous learning."
  (:require [clojure.set :as set]
            [holon.columns.temporal-memory :as tm]
            [holon.rng :as rng]
            [holon.sdr :as sdr]))

(def labels-before ["XABCDE" "YCBEAF" "GHIJKL" "WABCMN" "ZDBCAE"])
(def labels-after  ["XCBEAF" "YABCDE" "GABCMN" "WHIJKL" "ZDHICF"])

(defn letter-sdr
  "Letter A..Z as a contiguous block of `w` bits, as in the Python benchmark."
  ^longs [letter w]
  (let [i (- (int letter) (int \A))
        a (long-array w)]
    (dotimes [j w] (aset a j (+ (* i w) j)))
    a))

(defn random-vector
  "A random SDR of w active bits out of n."
  ^longs [rng n w]
  (sdr/sdr (rng/sample-indices rng n w)))

(defn high-order-chunk
  "The vectors for iteration `it`: on it % 10 == 3 a high-order sequence,
  otherwise one random vector. Returns {:vectors [...] :label string}."
  [rng it switchover w n]
  (if (= 3 (mod it 10))
    (let [s (rng/next-int! rng 5)
          label (if (<= it switchover)
                  (nth labels-before s)
                  (nth labels-after s))]
      {:label label :vectors (mapv #(letter-sdr % w) label)})
    {:label "." :vectors [(random-vector rng n w)]}))

(defn add-noise
  "Flip each active bit with probability `percent`: deactivate it and activate
  a random bit in 0..n-1."
  [rng vectors percent n]
  (mapv (fn [bits]
          (let [orig (vec bits)
                s (reduce (fn [s bit]
                            (if (< (rng/next-double! rng) (double percent))
                              (conj (disj s bit) (rng/next-int! rng n))
                              s))
                          (set orig) orig)]
            (vec (sort s))))
        vectors))

(defn predicted-active-columns
  "Columns both predicted and active."
  [model]
  (let [cpc (tm/get-cells-per-column model)
        p (set (map #(quot (long %) cpc) (vec (tm/get-predicted-cells model))))
        a (set (map #(quot (long %) cpc) (vec (tm/get-active-cells model))))]
    (set/intersection p a)))

(defn predicted-inactive-columns
  "Columns predicted but not active."
  [model]
  (let [cpc (tm/get-cells-per-column model)
        p (set (map #(quot (long %) cpc) (vec (tm/get-predicted-cells model))))
        a (set (map #(quot (long %) cpc) (vec (tm/get-active-cells model))))]
    (set/difference p a)))

(defn prediction-accuracy
  "pac / (pac + pic), 0 when nothing was predicted (computePredictionAccuracy
  in sequence_simulations.py)."
  ^double [model]
  (let [pac (count (predicted-active-columns model))
        pic (count (predicted-inactive-columns model))]
    (if (zero? (+ pac pic))
      0.0
      (/ (double pac) (double (+ pac pic))))))

(defn benchmark-params
  "Parameters of htmresearch's sequence_simulations.py runExperiment1,
  translated to the apical-tiebreak temporal memory."
  [overrides]
  (merge {:column-count 2048
          :cells-per-column 32
          :min-threshold 15
          :activation-threshold 15
          :reduced-basal-threshold 15
          :sample-size 40
          :basal-predicted-segment-decrement 0.01
          :initial-permanence 0.21
          :connected-permanence 0.50
          :permanence-increment 0.10
          :permanence-decrement 0.10
          :seed 42
          :apical-input-size 0}
         overrides))

(defn new-benchmark-tm
  ([] (new-benchmark-tm {}))
  ([overrides] (tm/sequence-memory (benchmark-params overrides))))

(defn stream-step
  "One iteration of the stream: learn (or not) on the chunk's vectors and
  return {:model :accuracies [...] :label}."
  [model rng it {:keys [switchover w n learn? noise]
                 :or {switchover 1000 w 40 n 2048 learn? true noise 0.0}}]
  (let [{:keys [vectors label]} (high-order-chunk rng it switchover w n)
        vectors (if (pos? (double noise))
                  (add-noise rng vectors noise n)
                  vectors)
        [model accs]
        (reduce (fn [[m accs] vec]
                  (let [m (tm/compute m vec (long-array 0) nil learn?)]
                    [m (conj accs (prediction-accuracy m))]))
                [model []] vectors)]
    {:model model :accuracies accs :label label}))

(defn run-stream
  "Run `iterations` steps of the benchmark from `model`, returning
  {:model :accuracies :switch-step} where accuracies has one score per
  timestep and :switch-step is the timestep at which the first switched
  sequence was presented (nil if none within the run)."
  [model rng iterations opts]
  (let [switchover (:switchover opts 1000)]
    (loop [i 0 m model accs [] switch-step nil]
      (if (< i (long iterations))
        (let [r (stream-step m rng i opts)
              switch-step (if (and (nil? switch-step)
                                   (> (long i) (long switchover))
                                   (not= "." (:label r)))
                            (count accs)
                            switch-step)]
          (recur (inc i) (:model r) (into accs (:accuracies r)) switch-step))
        {:model m :accuracies accs :switch-step switch-step}))))
