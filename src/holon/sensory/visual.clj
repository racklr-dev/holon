(ns holon.sensory.visual
  "Deterministic tiled visual/grid/frame encoder adapter.

  Frames are row-major height x width x channels finite numbers normalized
  from :value-range (default [0 1]). Tiles pool local mean and contrast and a
  per-tile delta/change channel versus the previous frame (motion-like change
  signal). Each tile lane quantizes a feature into one sparse bucket bit in
  disjoint SDR blocks :tile-mean, :tile-contrast and :tile-change."
  (:require [holon.sdr :as sdr]
            [holon.sensory :as sensory]))

(set! *unchecked-math* true)

(defn- check-frame-dims [{:keys [width height channels]}]
  (when-not (and (sensory/positive-int? width) (sensory/positive-int? height)
                 (sensory/positive-int? channels))
    (sensory/fail! "visual width/height/channels must be positive integers"
                   {:width width :height height :channels channels})))

(defn- check-grid [grid width height]
  (let [[cols rows] grid]
    (when-not (and (sequential? grid) (= 2 (count grid))
                   (sensory/positive-int? cols) (sensory/positive-int? rows)
                   (<= (long cols) (long width)) (<= (long rows) (long height)))
      (sensory/fail! "visual :grid [cols rows] must fit frame"
                     {:grid grid :width width :height height}))))

(defn- valid-visual-range? [r]
  (and (sequential? r) (= 2 (count r)) (every? sensory/finite? r)
       (< (double (first r)) (double (second r)))))

(defn- check-look-numeric [{:keys [buckets pooling event-threshold]}]
  (when-not (and (sensory/positive-int? buckets) (> (long buckets) 1))
    (sensory/fail! "visual :buckets must be integer > 1" {:buckets buckets}))
  (when-not (contains? #{:mean :max} pooling)
    (sensory/fail! "visual :pooling must be :mean or :max" {:pooling pooling}))
  (when-not (and (sensory/finite? event-threshold)
                 (<= 0.0 (double event-threshold) 1.0))
    (sensory/fail! "visual :event-threshold must be in [0,1]"
                   {:event-threshold event-threshold})))

(defn- check-look [{:keys [value-range id] :as o}]
  (check-look-numeric o)
  (when-not (valid-visual-range? value-range)
    (sensory/fail! "visual :value-range must be [lo hi] with lo < hi"
                   {:value-range value-range}))
  (when-not (keyword? id)
    (sensory/fail! "visual :id must be a keyword" {:id id})))

(defn- validate-opts [opts]
  (let [o (merge {:channels 1 :grid [8 6] :buckets 8 :pooling :mean
                  :value-range [0.0 1.0] :event-threshold 0.15
                  :id :visual} opts)
        {:keys [width height channels grid buckets pooling value-range
                event-threshold id]} o
        [cols rows] grid [lo hi] value-range]
    (check-frame-dims o)
    (check-grid grid width height)
    (check-look o)
    {:id id :width (long width) :height (long height) :channels (long channels)
     :grid [(long cols) (long rows)] :buckets (long buckets) :pooling pooling
     :value-range [(double lo) (double hi)]
     :event-threshold (double event-threshold)}))

(defn- normalize-value ^double [x [^double lo ^double hi]]
  (sensory/clamp01 (/ (- (double x) lo) (- hi lo))))

(defn- validate-frame [cfg input data]
  (let [{:keys [width height channels]} cfg
        expected (* (long width) (long height) (long channels))]
    (when (map? input)
      (doseq [k [:width :height :channels]]
        (when (and (contains? input k) (not= (long (get input k)) (long (get cfg k))))
          (sensory/fail! "visual input shape does not match adapter" {:field k :input input}))))
    (when-not (= expected (count data))
      (sensory/fail! "visual frame length mismatch" {:expected expected :actual (count data)}))
    (when-not (every? sensory/finite? data)
      (sensory/fail! "visual frame values must be finite numbers" {}))
    data))

(defn- tile-range [total i count]
  (let [start (quot (* (long i) (long total)) (long count))]
    [start (quot (* (inc (long i)) (long total)) (long count))]))

(defn- pixel-intensity [data channels idx]
  (let [base (* (long idx) (long channels))]
    (/ (reduce + 0.0 (for [c (range channels)]
                        (double (nth data (+ base (long c))))))
       (double channels))))

(defn- tile-values [cfg data [tx ty pool]]
  (let [{:keys [width height grid value-range]} cfg
        [cols rows] grid
        [x0 x1] (tile-range (long width) tx cols)
        [y0 y1] (tile-range (long height) ty rows)
        vals (for [y (range y0 y1) x (range x0 x1)]
               (normalize-value (pixel-intensity data (:channels cfg)
                                                 (+ (* y (long width)) x))
                                value-range))]
    (if (empty? vals)
      [0.0 0.0]
      (if (= pool :max)
        [(reduce max vals) (- (reduce max vals) (reduce min vals))]
        (let [m (/ (reduce + 0.0 vals) (double (count vals)))]
          [m (/ (reduce + 0.0 (map #(Math/abs (- (double %) m)) vals))
                (double (count vals)))])))))

(defn- pool-tiles [cfg data]
  (let [[cols rows] (:grid cfg)]
    (vec (for [ty (range rows) tx (range cols)]
           (tile-values cfg data [tx ty (:pooling cfg)])))))

(defn- tile-bits [tiles feature-idx buckets]
  (sdr/sdr (for [i (range (count tiles))
                 :let [v (nth (nth tiles i) feature-idx)]]
             (+ (* (long i) (long buckets)) (sensory/bucket v buckets)))))

(defn- tile-change [cur prev]
  (if (nil? prev)
    (vec (repeat (count cur) [0.0 0.0]))
    (vec (for [i (range (count cur))]
           (let [[m c] (nth cur i) [pm pc] (nth prev i)]
             [(sensory/clamp01 (* 0.5 (+ (Math/abs (- m pm)) (Math/abs (- c pc)))))
              0.0])))))

(defn- mean-of ^double [xs]
  (if (empty? xs) 0.0 (/ (reduce + 0.0 xs) (double (count xs)))))

(defn- visual-blocks [cfg tiles changes]
  (let [tiles-n (count tiles)
        widths (* (long tiles-n) (long (:buckets cfg)))
        mod :visual
        mean-vals (mapv first tiles)
        contrast-vals (mapv second tiles)
        change-vals (mapv first changes)]
    {:tile-mean {:modality mod :width widths
                 :sdr (tile-bits tiles 0 (:buckets cfg))}
     :tile-contrast {:modality mod :width widths
                     :sdr (tile-bits tiles 1 (:buckets cfg))}
     :tile-change {:modality mod :width widths
                   :sdr (tile-bits (vec (map vector change-vals)) 0 (:buckets cfg))}
     :_summary {:mean (mean-of mean-vals) :contrast (mean-of contrast-vals)
                :change (mean-of change-vals) :max-change (reduce max 0.0 change-vals)}}))

(defn- motion-event [cfg changes]
  (let [threshold (:event-threshold cfg)
        ids (vec (for [i (range (count changes))
                       :when (>= (double (first (nth changes i))) threshold)]
                   i))
        mx (reduce max 0.0 (map #(double (first %)) changes))]
    (if (seq ids)
      [{:kind :motion :tiles ids :max-change mx}]
      [])))

(defn- observe-frame [cfg state input]
  (let [data (validate-frame cfg input (sensory/raw-values input [:data :frame] "visual input needs numeric frame data"))
        tiles (pool-tiles cfg data)
        changes (tile-change tiles (:prev-tiles state))
        raw-blocks (visual-blocks cfg tiles changes)
        summary (:_summary raw-blocks)
        blocks (dissoc raw-blocks :_summary)
        events (motion-event cfg changes)
        frame-idx (inc (long (:frames state 0)))]
    [{:prev-tiles tiles :frames frame-idx}
     {:blocks blocks
      :scalars (assoc summary :frame-index frame-idx)
      :events events
      :metadata {:width (:width cfg) :height (:height cfg)
                 :channels (:channels cfg) :grid (:grid cfg)
                 :buckets (:buckets cfg) :pooling (:pooling cfg)
                 :value-range (:value-range cfg) :tile-count (count tiles)}}]))

(defn- decode-tile-block [obs block-id tiles buckets]
  (let [bits (:sdr (get-in obs [:blocks block-id]))]
    (vec (for [i (range tiles)]
           (let [prefix (* i buckets)
                 hit (some #(when (<= prefix (long %) (dec (+ prefix buckets)))
                              (- (long %) prefix))
                           bits)]
             (if hit (/ (double hit) (double (dec buckets))) 0.0))))))

(defn- decode-visual [obs]
  (let [meta (:metadata obs)
        tiles (* (long (first (:grid meta [1 1])))
                 (long (second (:grid meta [1 1]))))
        buckets (long (:buckets meta 8))]
    {:grid (:grid meta)
     :mean (decode-tile-block obs :tile-mean tiles buckets)
     :contrast (decode-tile-block obs :tile-contrast tiles buckets)
     :change (decode-tile-block obs :tile-change tiles buckets)}))

(defn adapter
  "Create a tiled visual adapter spec. Options: :id, :width, :height,
  :channels (default 1), :grid [cols rows] (default [8 6]), :buckets (>1,
  default 8), :pooling (:mean|:max), :value-range [lo hi], :event-threshold."
  [opts]
  (let [cfg (validate-opts opts)
        tiles (* (first (:grid cfg)) (second (:grid cfg)))
        block-width (* (long tiles) (long (:buckets cfg)))
        desc {:width (:width cfg) :height (:height cfg)
              :channels (:channels cfg) :grid (:grid cfg)
              :buckets (:buckets cfg) :pooling (:pooling cfg)
              :blocks {:tile-mean block-width :tile-contrast block-width
                       :tile-change block-width}}]
    {:id (:id cfg)
     :modalities [:visual]
     :describe desc
     :reset (fn [_] {:prev-tiles nil :frames 0})
     :observe (fn [state input] (observe-frame cfg state input))
     :encode (fn [state input] (observe-frame cfg state input))
     :decode (fn [obs] (decode-visual obs))}))
