(ns doom.pixels
  "Pixel-stage (D4) tile classification for the Doom adapter. The sidecar
  downsamples the GRAY8 frame to an 8x6 grid of tile intensities; this
  namespace computes an Itti-Koch-style center-surround saliency map at tile
  resolution (intensity contrast, temporal motion, local edge energy),
  classifies tiles as :bright/:dark/:motion/:edge, applies goal weights from
  the current drives, and encodes attended tiles as SDR items in the adapter
  item code space. Doom-specific; nothing here is required by the engine."
  (:require [clojure.set :as set]))

(def rows 6)
(def cols 8)
(def tile-count (* rows cols))
(def classes [:bright :dark :motion :edge])

(defn tile-code
  "8-bit SDR for a tile class x tile-index: 4 class bits in [0,16) and 4
  position bits in [16,208), so codes overlap by class or by position."
  [cls idx]
  (let [ci (max 0 (.indexOf ^java.util.List (vec classes) cls))
        idx (max 0 (min (dec tile-count) (long idx)))
        class-bits (range (* ci 4) (+ (* ci 4) 4))
        pos-bits (range (+ 16 (* idx 4)) (+ 20 (* idx 4)))]
    (long-array (vec (sort (distinct (concat class-bits pos-bits)))))))

(defn- grid-idx [r c] (+ (* r cols) c))

(defn- neighbors
  "3x3 neighborhood indices around tile i (bounds clipped, excludes self)."
  [i]
  (let [r (quot i cols) c (rem i cols)]
    (for [dr [-1 0 1] dc [-1 0 1]
          :when (not (and (zero? dr) (zero? dc)))
          :let [rr (+ r dr) cc (+ c dc)]
          :when (and (<= 0 rr (dec rows)) (<= 0 cc (dec cols)))]
      (grid-idx rr cc))))

(defn- tile-metrics
  [tiles prev-tiles]
  (let [vals (mapv #(double (or % 0.0)) tiles)
        prev (mapv #(double (or % 0.0)) prev-tiles)
        n (count vals)
        mean (if (pos? n) (/ (reduce + 0.0 vals) n) 0.0)
        sd (if (pos? n)
             (Math/sqrt (/ (reduce + 0.0 (map #(let [d (- % mean)] (* d d)) vals)) n))
             0.0)
        motion-avg (if (and (pos? n) (seq prev-tiles))
                     (/ (reduce + 0.0 (map #(Math/abs (- (nth vals %) (nth prev %))) (range n))) n)
                     0.0)]
    (mapv
     (fn [i]
       (let [v (nth vals i)
             nbrs (neighbors i)
             surround (if (seq nbrs)
                        (/ (reduce + 0.0 (map #(nth vals %) nbrs)) (count nbrs))
                        v)
             motion (if (seq prev-tiles)
                      (Math/abs (- v (nth prev i)))
                      0.0)
             edge-vals (for [j (neighbors i)
                             :when (or (= (quot j cols) (quot i cols))
                                       (= (rem j cols) (rem i cols)))]
                         (Math/abs (- v (nth vals j))))
             edge (if (seq edge-vals)
                    (/ (reduce + 0.0 edge-vals) (count edge-vals))
                    0.0)
             contrast (Math/abs (- v surround))]
         {:index i
          :row (quot i cols) :col (rem i cols)
          :value v :mean mean :sd sd
          :contrast contrast :motion motion :edge edge}))
     (range n))))

(defn classify-tiles
  "Classify the 8x6 tile grid into per-tile classes and saliency metrics.
  opts may set thresholds {:bright 15 :dark 15 :motion 6 :edge 8}."
  ([tiles] (classify-tiles tiles nil nil {}))
  ([tiles prev-tiles scalars] (classify-tiles tiles prev-tiles scalars {}))
  ([tiles prev-tiles scalars opts]
   (let [thr (merge {:bright 15.0 :dark 15.0 :motion 6.0 :edge 8.0} (or opts {}))
         metric-rows (tile-metrics tiles prev-tiles)
         weights (fn [cls]
                   (let [health (double (or (:health scalars) 100.0))
                         ammo (double (or (:ammo-frac scalars) 1.0))
                         threat (long (or (:threat scalars) 0))]
                     (case cls
                       :bright (+ 1.0 (if (< health 70.0) 2.0 0.0)
                                  (if (< ammo 0.3) 1.5 0.0)
                                  (if (pos? threat) 0.5 0.0))
                       :dark (+ 1.0 (if (< health 70.0) 0.5 0.0))
                       :motion (+ 1.0 (if (pos? threat) 1.5 0.0))
                       :edge 1.0
                       1.0)))
         with-classes
         (mapv
          (fn [{:keys [value mean contrast motion edge] :as m}]
            (let [bright? (> value (+ mean (double (:bright thr))))
                  dark? (< value (- mean (double (:dark thr))))
                  motion? (> motion (double (:motion thr)))
                  edge? (> edge (double (:edge thr)))
                  cls-set (cond-> #{}
                            bright? (conj :bright)
                            dark? (conj :dark)
                            motion? (conj :motion)
                            edge? (conj :edge))
                  cls-set (if (seq cls-set)
                            cls-set
                            #{(if (>= value mean) :bright :dark)})
                  ;; Primary class is the one with the highest goal weight,
                  ;; tie-broken by the class metric.
                  score (fn [cls] (* (weights cls)
                                     (case cls
                                       :bright (- value mean)
                                       :dark (- mean value)
                                       :motion motion
                                       :edge edge)))
                  primary (first (sort-by (fn [cls] [(- (score cls))
                                                     (.indexOf ^java.util.List (vec classes) cls)])
                                          cls-set))
                  salience (+ (* 0.5 contrast) (* 1.5 motion) (* 0.4 edge)
                              0.05)
                  priority (* salience (weights primary))
                  novelty (if motion? 1.0 0.5)]
              (assoc m
                     :classes cls-set
                     :primary primary
                     :salience salience
                     :priority priority
                     :novelty novelty
                     :goal-weight (weights primary))))
          metric-rows)]
     with-classes)))

(defn attended
  "Top-k tiles by goal-weighted priority, strongest first (ties by row/col)."
  [classified k]
  (->> classified
       (sort-by (fn [t] [(- (double (:priority t 0.0))) (:row t) (:col t)]))
       (take (max 1 (long k)))
       vec))

(defn items-for
  "Observation items for the pixel mode: one item per attended tile with its
  primary class, SDR code, goal-weighted salience and novelty."
  [raw config scalars prev-tiles]
  (let [tiles (:tiles raw [])
        classified (classify-tiles tiles prev-tiles scalars (:pixel-opts config))
        k (long (or (:pixel-attended config) 6))
        top (attended classified k)]
    (into {}
          (for [{:keys [index primary priority novelty classes]} top]
            [(keyword (str "tile-" index "-" (name primary)))
             {:code (tile-code primary index)
              :category :tile
              :class primary
              :classes classes
              :tile index
              :salience (double priority)
              :novelty (double novelty)}]))))

;; --- attention evaluation against labels --------------------------------------------------

(defn label-tile
  "Tile index covering the center of a label bbox, or nil."
  [label width height]
  (let [cx (+ (double (:x label 0)) (/ (double (:w label 0)) 2.0))
        cy (+ (double (:y label 0)) (/ (double (:h label 0)) 2.0))
        c (min (dec cols) (max 0 (long (Math/floor (* cols (/ cx (max 1.0 width)))))))
        r (min (dec rows) (max 0 (long (Math/floor (* rows (/ cy (max 1.0 height)))))))]
    (grid-idx r c)))

(defn overlap-metrics
  "Compare attended tile indices with the tiles containing labeled entities.
  Returns precision/recall over tiles and the chance hit rate (attended *
  label-tiles / total-tiles)."
  [attended-indices label-tiles]
  (let [a (set attended-indices)
        l (set label-tiles)
        hits (count (clojure.set/intersection a l))
        chance (if (pos? tile-count)
                 (/ (* (double (count a)) (double (count l))) (double tile-count))
                 0.0)]
    {:attended (count a)
     :label-tiles (count l)
     :hits hits
     :precision (if (pos? (count a)) (/ (double hits) (double (count a))) 0.0)
     :recall (if (pos? (count l)) (/ (double hits) (double (count l))) 0.0)
     :chance-hits chance}))
