(ns doom.spatial-tracker
  "A10 Doom egocentric spatial tracker adapter (S1, opt-in): heading
  integration with calibrated turn rate, egocentric detections -> allocentric
  A5 positions (fixed metres->degrees scale, base res 23 ~1.03m cells /
  res22 ~2.05m), per-class bounded track memory with nearest-position
  association and confidence decay, and a 200-bit D2 where-block (8 heading
  sector bits + 3 classes x 64 coarse-cell bins at res 19) appended at fixed
  offsets [627,827) beyond the existing 627-bit D2 predictor input. Adapter
  code only; engine defaults untouched."
  (:require [holon.rng :as rng]
            [holon.spatial :as spatial]))

(set! *unchecked-math* true)

(def turn-rate-prior 1.25) ; deg per tic; prior only, never assumed
(def half-fov-deg 45.0)
(def deg-per-metre 5.0e-6) ; 1 degree = 200,000 m
(def metres-per-degree 200000.0)
(def map-resolution 23) ; ~1.03 m edge; res22 ~2.05 m (res22/23 ~1-2 m)
(def coarse-resolution 19) ; ~16.4 m cells under fixed scale
(def bucket-distances {:near 2.0 :mid 5.0 :far 9.0})
(def association-radius-m 3.0)
(def max-tracks-per-class 8)
(def confidence-min 0.1)
(def confidence-decay 0.85)
(def confidence-gain 0.2)
(def frame-skip 4)
(def max-miss-ticks (* 24 frame-skip))
(def where-width 200)
(def heading-bits 8)
(def where-classes [:enemy :health :ammo])
(def where-bins-per-class 64)
(def d2-base-width 627)
(def where-offset d2-base-width)

(defn make-tracker
  "New tracker state. Options: :turn-rate (deg/tic), :heading-integration?
  (default true), :seed (shuffled control), :frame-skip."
  ([] (make-tracker {}))
  ([{:keys [turn-rate heading-integration? seed frame-skip max-miss-ticks]
     :or {turn-rate turn-rate-prior heading-integration? true
          seed spatial/seed frame-skip 4 max-miss-ticks 96}}]
   {:turn-rate (double turn-rate)
    :heading-integration? (boolean heading-integration?)
    :yaw-deg 0.0
    :tic 0
    :frame-skip (long frame-skip)
    :max-miss-ticks (long max-miss-ticks)
    :seed (long seed)
    :tracks []
    :next-id 1}))

(defn integrate-heading
  "Integrate yaw (degrees) by turn-rate * tics for :left/:right; advances
  tracker tic clock. Heading integration off leaves yaw fixed."
  [tracker turn tics]
  (let [tics (long (or tics frame-skip))
        dir (case turn :left -1.0 :right 1.0 0.0)
        yaw (double (:yaw-deg tracker 0.0))
        yaw' (if (:heading-integration? tracker true)
               (+ yaw (* (double (:turn-rate tracker turn-rate-prior))
                         (double tics) dir))
               yaw)]
    (-> tracker
        (assoc :yaw-deg yaw')
        (update :tic (fnil + 0) tics))))

(defn- median [xs]
  (let [sv (vec (sort (map double xs)))
        n (count sv)]
    (if (zero? n)
      0.0
      (if (odd? n)
        (double (nth sv (quot n 2)))
        (* 0.5 (+ (double (nth sv (dec (quot n 2))))
                  (double (nth sv (quot n 2)))))))))

(defn- quantile-val [sorted p]
  (let [n (count sorted)]
    (if (pos? n)
      (double (nth sorted (max 0 (min (dec n)
                                      (long (Math/floor (* p (dec n))))))))
      0.0)))

(defn turn-rate-from-observations
  "Calibration protocol reducer: observations are maps
  {:turn :left|:right, :delta-bearing-deg d, :tics n}. Returns {:ok bool
  :n :turn-rate :left-median :right-median :iqr}; fewer than 4 valid
  observations -> :ok false and :turn-rate nil (never substitute prior)."
  [observations]
  (let [obs (vec (filter (fn [o]
                           (let [t (long (or (:tics o) 0))
                                 d (:delta-bearing-deg o)]
                             (and (pos? t) (number? d))))
                         observations))
        rates (mapv (fn [o]
                      (let [t (long (:tics o))]
                        {:rate (/ (Math/abs (double (:delta-bearing-deg o)))
                                  (double t))
                         :turn (:turn o)}))
                    obs)
        values (mapv :rate rates)
        left (mapv :rate (filter #(= :left (:turn %)) rates))
        right (mapv :rate (filter #(= :right (:turn %)) rates))
        n (count values)]
    (if (< n 4)
      {:ok false :n n :turn-rate nil
       :left-median (when (seq left) (median left))
       :right-median (when (seq right) (median right))
       :iqr (when (seq values)
              (let [sv (vec (sort values))]
                (- (quantile-val sv 0.75) (quantile-val sv 0.25))))}
      (let [sv (vec (sort values))]
        {:ok true :n n
         :turn-rate (median values)
         :left-median (when (seq left) (median left))
         :right-median (when (seq right) (median right))
         :iqr (- (quantile-val sv 0.75) (quantile-val sv 0.25))}))))

(defn metres->lon-lat
  "Fixed Doom abstract A5 frame scale: 1 degree = 200,000 m; x east, y north."
  [x y]
  [(* (double x) deg-per-metre) (* (double y) deg-per-metre)])

(defn detection->allocentric
  "Convert an egocentric D2 detection {:class :bearing :distance} to an
  allocentric position/A5 address using current tracker yaw."
  [tracker detection]
  (let [bearing (double (:bearing detection 0.0))
        bearing-deg (* bearing half-fov-deg)
        world-deg (+ (double (:yaw-deg tracker 0.0)) bearing-deg)
        rad (Math/toRadians world-deg)
        r (double (get bucket-distances (:distance detection) 5.0))
        x (* r (Math/sin rad))
        y (* r (Math/cos rad))
        [lon lat] (metres->lon-lat x y)
        addr (spatial/lon-lat->cell [lon lat] map-resolution)]
    (assoc detection
           :x x :y y :lon lon :lat lat :address addr
           :bearing-deg bearing-deg :world-bearing-deg world-deg)))

(defn- dist2 [ax ay bx by]
  (+ (* (- (double ax) (double bx)) (- (double ax) (double bx)))
     (* (- (double ay) (double by)) (- (double ay) (double by)))))

(defn update-tracks
  "Associate allocentric detections to same-class tracks by nearest position
  within association-radius-m, update matched tracks, decay unseen
  confidence, drop low-confidence/old tracks, prune per class to
  max-tracks-per-class. Does not integrate heading (see track-step)."
  [tracker detections tics]
  (let [now (long (or (:tic tracker) 0))
        dets (mapv #(detection->allocentric tracker %) detections)
        tracks0 (vec (:tracks tracker))
        next-id0 (long (or (:next-id tracker) 1))
        radius2 (* association-radius-m association-radius-m)]
    (let [{:keys [tracks matched-ids next-id]}
          (reduce
           (fn [{:keys [tracks matched-ids next-id]} det]
             (let [cls (:class det)
                   cands (for [t tracks
                               :when (and (= cls (:class t))
                                          (not (contains? matched-ids (:id t))))]
                           [t (dist2 (:x t) (:y t) (:x det) (:y det))])
                   best (first (sort-by (fn [[t d]] [d (:id t)]) cands))]
               (if (and best (<= (double (second best)) radius2))
                 (let [t (first best)]
                   {:tracks (mapv (fn [x]
                                    (if (= (:id x) (:id t))
                                      (assoc x
                                             :x (:x det) :y (:y det)
                                             :address (:address det)
                                             :last-seen-tic now
                                             :confidence (min 1.0
                                                              (+ (double (:confidence x 1.0))
                                                                 confidence-gain)))
                                      x))
                                  tracks)
                    :matched-ids (conj matched-ids (:id t))
                    :next-id next-id})
                 (let [nt {:id next-id :class cls
                           :x (:x det) :y (:y det)
                           :address (:address det)
                           :last-seen-tic now
                           :confidence 1.0}]
                   {:tracks (conj tracks nt)
                    :matched-ids matched-ids
                    :next-id (inc next-id)}))))
           {:tracks tracks0 :matched-ids #{} :next-id next-id0}
           dets)
          max-miss (long (:max-miss-ticks tracker 96))
          decayed (mapv (fn [t]
                          (if (contains? matched-ids (:id t))
                            t
                            (update t :confidence #(* confidence-decay (double %)))))
                        tracks)
          kept (filterv (fn [t]
                          (and (>= (double (:confidence t)) confidence-min)
                               (<= (- now (long (:last-seen-tic t 0))) max-miss)))
                        decayed)
          per-class (group-by :class kept)
          pruned (vec (mapcat
                       (fn [[_ ts]]
                         (let [ts (vec (sort-by (fn [t]
                                                 [(double (:confidence t))
                                                  (long (:last-seen-tic t 0))
                                                  (long (:id t))])
                                               ts))]
                           (if (> (count ts) max-tracks-per-class)
                             (subvec ts (- (count ts) max-tracks-per-class))
                             ts)))
                       per-class))]
      (assoc tracker
             :tracks (vec (sort-by :id pruned))
             :next-id next-id))))

(defn track-step
  "One decision: integrate heading for the action/tics, then update tracks
  from egocentric detections observed at the end of the step."
  ([tracker action detections]
   (let [tics (long (or (:tics action) (:frame-skip tracker) frame-skip))
         t' (integrate-heading tracker (:turn action) tics)]
     (update-tracks t' detections tics))))

(defn- fnv1a32-cell ^long [cell]
  (loop [i 0 h 2166136261]
    (if (< i 8)
      (let [shift (* (- 7 i) 8)
            b (bit-and (unsigned-bit-shift-right (long cell) shift) 0xff)]
        (recur (inc i)
               (bit-and (* (bit-xor (long h) (long b)) 16777619)
                        0xffffffff)))
      (long h))))

(defn- shuffled-coarse-cell [seed track]
  (let [r (rng/make-rng (long (+ seed (long (:id track 0)))))
        lon (- (* (rng/next-double! r) 360.0) 180.0)
        lat (- (* (rng/next-double! r) 180.0) 90.0)]
    (spatial/lon-lat->cell [lon lat] coarse-resolution)))

(defn where-block
  "D2 where-block: 8 heading-sector one-hot bits + 3 classes x 64 coarse
  res19 bins for top-2 nearest tracks per class. opts: :shuffled-cells?,
  :seed, :top-k (default 2). Returns sparse support sorted by bit index."
  ([tracker] (where-block tracker {}))
  ([tracker {:keys [shuffled-cells? seed top-k]
             :or {shuffled-cells? false seed spatial/seed top-k 2}}]
   (let [yaw (double (:yaw-deg tracker 0.0))
         sector (long (mod (long (Math/floor (/ (mod (+ yaw 22.5) 360.0) 45.0))) 8))
         class-index (into {} (map-indexed (fn [i c] [c i]) where-classes))
         entries (reduce
                  (fn [acc cls]
                    (if-let [ci (get class-index cls)]
                      (let [ts (->> (:tracks tracker)
                                    (filter #(= cls (:class %)))
                                    (sort-by (fn [t]
                                               [(dist2 0.0 0.0 (:x t) (:y t))
                                                (long (:id t))]))
                                    (take (long top-k)))]
                        (reduce
                         (fn [acc t]
                           (let [cell (if shuffled-cells?
                                        (shuffled-coarse-cell seed t)
                                        (let [[lon lat] (metres->lon-lat (:x t) (:y t))]
                                          (spatial/lon-lat->cell [lon lat] coarse-resolution)))
                                 bin (mod (fnv1a32-cell cell) where-bins-per-class)
                                 bit (+ heading-bits (* (long ci) where-bins-per-class) bin)]
                             (conj acc bit)))
                         acc ts))
                      acc))
                  #{sector} where-classes)
         support (vec (sort (map (fn [b] [(long b) 1.0]) entries)))]
     {:width where-width
      :support support
      :support-size (count support)
      :sparsity (double (/ (count support) (double where-width)))
      :heading-sector sector})))

(defn where-bits
  "Sorted long-array of where-block bit indices (0..199)."
  ([tracker] (where-bits tracker {}))
  ([tracker opts]
   (long-array (mapv first (:support (where-block tracker opts))))))

(defn append-where-block
  "Append tracker where bits at fixed offsets [d2-base-width, d2-base-width +
  where-width) beyond the existing 627-bit D2 predictor input (token/item
  block unchanged). Nil tracker returns base unchanged (off path)."
  ([base-sdr tracker]
   (if (nil? tracker)
     base-sdr
     (let [bits (vec (where-bits tracker {}))
           offsets (map #(+ where-offset (long %)) bits)]
       (long-array (vec (sort (distinct (concat (map long base-sdr) offsets))))))))
  ([base-sdr tracker opts]
   (if (nil? tracker)
     base-sdr
     (let [bits (vec (where-bits tracker opts))
           offsets (map #(+ where-offset (long %)) bits)]
       (long-array (vec (sort (distinct (concat (map long base-sdr) offsets))))))))
  )
