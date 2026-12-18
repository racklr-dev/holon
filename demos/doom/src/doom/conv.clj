(ns doom.conv
  "Phase 8 pixel conv front-end for the Doom adapter. Fixed hand-designed
  5x5 stride-2 valid kernels (and seeded Gaussian random-projection kernels)
  over a 40x30 mean-pooled gray grid, per-map max normalization, 3-sector x
  4-band max pooling, 12-bit attribute item codes inside the existing 256-bit
  item block, and pixel-derived bearing/threat/proximity targets. Pure and
  offline-testable; engine sources are untouched."
  (:require [holon.rng :as rng]))

(set! *unchecked-math* true)

(def grid-rows 40)
(def grid-cols 30)
(def grid-size (* grid-rows grid-cols))
(def kernel-size 5)
(def stride 2)
(def map-rows 18)
(def map-cols 13)
(def map-cells (* map-rows map-cols))
(def sectors 3)
(def bands 4)
(def bucket-count (* sectors bands))
(def bucket-threshold 0.25)
(def top-q 2)
(def randproj-seed 20261218)
(def response-epsilon 1.0e-9)

(def classes
  [:dog-small :dog-medium :dog-large :edge-h :edge-v :edge-d1 :edge-d2 :motion])

(def rp-classes
  (mapv #(keyword (str "rp-" %)) (range 8)))

(def sector-names [:left :center :right])

(defn- kidx [r c] (+ (* (long r) kernel-size) (long c)))

(defn- make-kernel [f]
  (vec (for [r (range kernel-size) c (range kernel-size)]
         (double (f r c)))))

(defn- named-kernels []
  (let [center 2
        inner? (fn [r c] (and (<= 1 r 3) (<= 1 c 3)))
        dog-small (make-kernel
                   (fn [r c]
                     (cond
                       (and (= r 2) (= c 2)) 1.0
                       (and (<= 1 r 3) (<= 1 c 3)) (- (/ 1.0 8.0))
                       :else 0.0)))
        dog-medium (make-kernel
                    (fn [r c]
                      (if (inner? r c) (/ 1.0 9.0) (- (/ 1.0 16.0)))))
        dog-large (make-kernel
                   (fn [r c]
                     (if (and (= r 2) (= c 2)) 1.0 (- (/ 1.0 24.0)))))
        edge-h (make-kernel
                (fn [r _]
                  (cond (<= r 1) 0.1
                        (>= r 3) -0.1
                        :else 0.0)))
        edge-v (make-kernel
                (fn [_ c]
                  (cond (<= c 1) 0.1
                        (>= c 3) -0.1
                        :else 0.0)))
        edge-d1 (make-kernel
                 (fn [r c]
                   (cond (< r c) 0.1
                         (> r c) -0.1
                         :else 0.0)))
        edge-d2 (make-kernel
                 (fn [r c]
                   (let [s (+ r c)]
                     (cond (< s 4) 0.1
                           (> s 4) -0.1
                           :else 0.0))))
        motion (make-kernel
                (fn [r c]
                  (if (inner? r c) 1.0 0.0)))]
    [dog-small dog-medium dog-large edge-h edge-v edge-d1 edge-d2 motion]))

(def ^:private named-kernels-vec (named-kernels))

(defn gaussian-kernels
  "The 8 seeded Gaussian 5x5 kernels (seed 20261218), generated with
  holon.rng SplitMix64 and Box-Muller (two uniform draws per entry)."
  []
  (let [r (rng/make-rng randproj-seed)
        twopi (* 2.0 3.141592653589793)]
    (vec
     (for [_ (range 8)]
       (vec
        (for [_ (range 25)]
          (let [u1 (max 1.0e-12 (double (rng/next-double! r)))
                u2 (double (rng/next-double! r))]
            (* (Math/sqrt (* -2.0 (Math/log u1)))
               (Math/cos (* twopi u2))))))))))

(def ^:private gaussian-kernels-vec (gaussian-kernels))

(defn- as-longs [grid]
  (cond
    (nil? grid) (vec (repeat grid-size 0))
    (= grid-size (count grid)) (vec grid)
    :else (throw (ex-info "pixel grid must have 1200 values (40x30)"
                          {:count (count grid)}))))

(defn normalize-grid
  "Clamp raw 0..255 grid values and scale to [0,1]."
  [grid]
  (let [g (as-longs grid)]
    (mapv (fn [v]
            (/ (double (max 0 (min 255 (long v)))) 255.0))
          g)))

(defn- conv-map
  "Valid 5x5 stride-2 conv of a normalized 40x30 grid with 5x5 kernel.
  mode :abs takes absolute response, :sum returns the signed/magnitude sum
  (used for nonnegative motion)."
  [^doubles g kernel mode]
  (let [^doubles k (double-array kernel)
        out (double-array map-cells)]
    (dotimes [i map-rows]
      (let [r0 (* (long i) stride)]
        (dotimes [j map-cols]
          (let [c0 (* (long j) stride)
                acc
                (loop [kr 0 acc 0.0]
                  (if (< kr kernel-size)
                    (let [row (* (+ r0 kr) grid-cols)
                          ak (* kr kernel-size)
                          a2 (loop [kc 0 a acc]
                               (if (< kc kernel-size)
                                 (let [w (aget k (+ ak kc))
                                       v (aget g (+ row c0 kc))]
                                   (recur (inc kc) (+ a (* w v))))
                                 a))]
                      (recur (inc kr) a2))
                    acc))
                raw-v (if (= mode :abs) (Math/abs acc) acc)
                v (if (< raw-v response-epsilon) 0.0 raw-v)]
            (aset out (+ (* (long i) map-cols) (long j)) v)))))
    (vec (for [x (range map-cells)] (aget out x)))))

(defn- map-max ^double [m]
  (loop [i 0 mx 0.0]
    (if (< i (count m))
      (let [v (double (nth m i))] (recur (inc i) (max mx v)))
      mx)))

(defn- normalize-map [m]
  (let [mx (map-max m)]
    (if (> mx response-epsilon)
      (mapv #(/ (double %) mx) m)
      (vec (repeat map-cells 0.0)))))

(defn- sector-of-col [c]
  (min 2 (long (Math/floor (* 3.0 (/ (double c) (double map-cols)))))))

(defn- band-of-row
  "Bottom-up band index: top->bottom far(3), mid(2), mid(1), near(0)."
  [r]
  (- 3 (min 3 (long (Math/floor (* 4.0 (/ (double r) (double map-rows))))))))

(defn- pooled-buckets
  "12 max-pooled buckets indexed by sector*4 + band (sector 0..2, band 0..3)."
  [m]
  (let [out (double-array bucket-count)]
    (dotimes [idx bucket-count] (aset out idx 0.0))
    (dotimes [r map-rows]
      (let [b (band-of-row r)]
        (dotimes [c map-cols]
          (let [s (sector-of-col c)
                bi (+ (* (long s) 4) (long b))
                v (double (nth m (+ (* (long r) map-cols) (long c))))]
            (when (> v (aget out bi))
              (aset out bi v))))))
    (vec (for [i (range bucket-count)] (aget out i)))))

(defn- class-index [cls]
  (or (first (keep-indexed (fn [i x] (when (= x cls) i)) classes))
      (let [nm (name cls)]
        (when (and (>= (count nm) 4) (= "rp-" (subs nm 0 3)))
          (parse-long (subs nm 3))))
      (throw (ex-info "unknown conv class" {:class cls}))))

(defn pixel-code
  "E2/E3 12-bit item code: class ci*4..+3 (0..31), sector 32+s*4..+3
  (32..43), band 44+b*4..+3 (44..59)."
  [cls sector band]
  (let [ci (long (class-index cls))
        s (max 0 (min 2 (long sector)))
        b (max 0 (min 3 (long band)))
        bits (concat (range (* ci 4) (+ (* ci 4) 4))
                     (range (+ 32 (* s 4)) (+ 36 (* s 4)))
                     (range (+ 44 (* b 4)) (+ 48 (* b 4))))]
    (long-array (vec (sort (distinct bits))))))

(defn nopool-code
  "E4 code: class bits ci*4..+3 plus 8-bit cell index r*13+c at bits 60..67."
  [cls r c]
  (let [ci (long (class-index cls))
        idx (+ (* (long r) map-cols) (long c))
        cell-bits (for [k (range 8)
                        :when (pos? (bit-and (long idx) (bit-shift-left 1 k)))]
                    (+ 60 (long k)))
        bits (concat (range (* ci 4) (+ (* ci 4) 4)) cell-bits)]
    (long-array (vec (sort (distinct bits))))))

(defn- select-top-buckets [vals]
  (->> (map-indexed (fn [idx v] [(quot idx 4) (rem idx 4) (double v)]) vals)
       (filter (fn [[_ _ v]] (>= v bucket-threshold)))
       (sort-by (fn [[s b v]] [(- v) s b]))
       (take top-q)
       vec))

(defn- strongest-bucket
  "Global strongest bucket across raw and normalized pooled maps; returns
  {:class ci :sector s :band b :value v} or nil. Tie-break: highest raw
  bucket value, then class index asc, sector asc, band asc."
  [raw-pooled norm-pooled]
  (let [cands
        (for [ci (range 8)
              idx (range bucket-count)
              :let [nv (double (nth (nth norm-pooled ci) idx))
                    rv (double (nth (nth raw-pooled ci) idx))]
              :when (pos? nv)]
          {:class ci :sector (quot idx 4) :band (rem idx 4)
           :norm nv :raw rv})]
    (when (seq cands)
      (first (sort-by (fn [c] [(- (double (:norm c)))
                                (- (double (:raw c)))
                                (long (:class c))
                                (long (:sector c))
                                (long (:band c))])
                      cands)))))

(defn- strongest-cell
  "E4 strongest exact cell among normalized maps; returns
  {:class ci :row r :col c :raw rv :norm nv} or nil."
  [raw-maps norm-maps]
  (let [cands
        (for [ci (range 8)
              idx (range map-cells)
              :let [nv (double (nth (nth norm-maps ci) idx))
                    rv (double (nth (nth raw-maps ci) idx))]
              :when (pos? nv)]
          {:class ci :row (quot idx map-cols) :col (rem idx map-cols)
           :norm nv :raw rv})]
    (when (seq cands)
      (first (sort-by (fn [c] [(- (double (:norm c)))
                                (- (double (:raw c)))
                                (long (:class c))
                                (long (:row c))
                                (long (:col c))])
                      cands)))))

(defn- weighted-bearing [raw-maps]
  (let [m1 (nth raw-maps 1)
        m7 (nth raw-maps 7)]
    (loop [r 0 c 0 wsum 0.0 acc 0.0]
      (if (>= r map-rows)
        (if (pos? wsum)
          (max -1.0 (min 1.0 (/ acc wsum)))
          0.0)
        (if (>= c map-cols)
          (recur (inc r) 0 wsum acc)
          (let [idx (+ (* (long r) map-cols) (long c))
                w (+ (double (nth m1 idx)) (double (nth m7 idx)))
                col-norm (- (* 2.0 (/ (+ (double c) 0.5) (double map-cols))) 1.0)]
            (recur r (inc c) (+ wsum w) (+ acc (* w col-norm)))))))))

(defn- build-targets [raw-maps norm-maps raw-pooled norm-pooled encoder]
  (let [bearing (weighted-bearing raw-maps)
        threat (if (>= (map-max (nth raw-maps 1)) 0.30) 1 0)
        strongest (if (= encoder :nopool)
                    (when-let [c (strongest-cell raw-maps norm-maps)]
                      (let [band (band-of-row (:row c))]
                        {:class (:class c) :sector (sector-of-col (:col c))
                         :band band :row (:row c) :col (:col c)}))
                    (strongest-bucket raw-pooled norm-pooled))
        prox (if strongest
               (- 1.0 (/ (double (:band strongest)) 3.0))
               0.0)]
    {:enemy-bearing bearing
     :threat threat
     :enemy-prox prox
     :strongest-band (:band strongest)
     :strongest-sector (:sector strongest)
     :strongest-class (:class strongest)}))

(defn encode-grid
  "Encode a 40x30 raw gray grid (and optional previous grid) with encoder
  :conv (E2), :randproj (E3), or :nopool (E4). Returns {:items ... :targets
  ... :raw-maps ... :normalized-maps ... :kernels ... :classes ...}."
  ([grid prev-grid] (encode-grid grid prev-grid {}))
  ([grid prev-grid {:keys [encoder] :or {encoder :conv}}]
   (let [encoder (keyword encoder)
         kernels (case encoder
                   :conv named-kernels-vec
                   :nopool named-kernels-vec
                   :randproj gaussian-kernels-vec)
         class-list (if (= encoder :randproj) rp-classes classes)
         g (normalize-grid grid)
         prev (when prev-grid (normalize-grid prev-grid))
         ^doubles gd (double-array g)
         ^doubles diff (if prev
                         (let [^doubles pd (double-array prev)
                               d (double-array grid-size)]
                           (dotimes [i grid-size]
                             (aset d i (Math/abs (- (aget gd i) (aget pd i)))))
                           d)
                         (double-array grid-size))
         raw-maps
         (vec
          (for [ci (range 8)]
            (let [k (nth kernels ci)]
              (if (and (not= encoder :randproj) (= ci 7))
                ;; motion kernel uses |grid_t - grid_{t-1}| with 3x3 window
                (conv-map diff k :sum)
                (conv-map gd k :abs)))))
         norm-maps (mapv normalize-map raw-maps)
         pooled-norm (mapv pooled-buckets norm-maps)
         pooled-raw (mapv #(pooled-buckets %) raw-maps)
         items
         (if (= encoder :nopool)
           (into {}
                 (for [ci (range 8)
                       :let [nm (nth norm-maps ci)
                             cls (nth class-list ci)
                             cells (->> (map-indexed
                                         (fn [idx v]
                                           [(quot idx map-cols)
                                            (rem idx map-cols)
                                            (double v)]) nm)
                                        (filter (fn [[_ _ v]] (>= v bucket-threshold)))
                                        (sort-by (fn [[r c v]] [(- v) r c]))
                                        (take top-q))]
                       [r c v] cells]
                   [(keyword (str "nopool-" (name cls) "-r" r "-c" c))
                    {:code (nopool-code cls r c)
                     :category :conv
                     :class cls
                     :row r :col c
                     :band (band-of-row r)
                     :value v
                     :salience v
                     :novelty 1.0}]))
           (into {}
                 (for [ci (range 8)
                       :let [cls (nth class-list ci)
                             sel (select-top-buckets (nth pooled-norm ci))]
                       [s b v] sel]
                   [(keyword (str "conv-" (name cls) "-s" s "-b" b))
                    {:code (pixel-code cls s b)
                     :category :conv
                     :class cls
                     :sector (nth sector-names s)
                     :sector-index s
                     :band b
                     :value v
                     :salience v
                     :novelty 1.0}])))
         targets (build-targets raw-maps norm-maps pooled-raw pooled-norm encoder)]
     {:encoder encoder
      :classes class-list
      :kernels kernels
      :raw-maps raw-maps
      :normalized-maps norm-maps
      :items items
      :targets targets})))
