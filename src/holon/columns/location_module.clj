(ns holon.columns.location-module
  "Grid cell modules: positions in a reference frame.

  A direct port of ThresholdedGaussian2DLocationModule from htmresearch
  (htmresearch/algorithms/location_modules.py, Numenta, AGPL-3.0). A module is
  a rhombus of cells packed hexagonally that tiles the plane. Its activity is
  one or more bumps, kept as phases in [0,1)^2. A move shifts every bump. A
  sensed input that was learned at a position activates that position again,
  and several bumps mean several positions are still possible.

  Several modules with different scales and orientations together tell apart
  far more positions than they have cells.

  Differences from the original: values are immutable maps apart from the
  connection arrays, and a module without any bump has no active or learning
  cells (the original would then learn on every cell)."
  (:require [holon.columns.connections :as conn]
            [holon.rng :as rng]
            [jolt.native :refer [native]]))

(set! *unchecked-math* true)

(def rat-bump-sigma
  "Estimated width of a bump in rat entorhinal cortex, in rhombus edges."
  0.18172)

(def default-params
  {:activation-threshold 10
   :initial-permanence 0.21
   :connected-permanence 0.50
   :learning-threshold 10
   :sample-size 20
   :permanence-increment 0.1
   :permanence-decrement 0.0
   :max-synapses-per-segment -1
   ;; Optional second part of every segment: what thing the place belongs to.
   ;; Both parts must match when a context is given.
   :context-input-size 0
   :context-threshold 8
   :context-sample-size 10
   :seed 42})

(defn gaussian ^double [^double sigma ^double d]
  (Math/exp (- (/ (* d d) (* 2.0 sigma sigma)))))

(defn reliable-active-firing-rate
  "chooseReliableActiveFiringRate: a firing threshold low enough that a cell
  chosen while learning stays active for every phase it may stand for."
  ([cells-per-axis bump-sigma]
   (reliable-active-firing-rate cells-per-axis bump-sigma 0.0))
  ([cells-per-axis bump-sigma minimum-active-diameter]
   (let [diameter (* 2.0 (/ 1.0 (double cells-per-axis)) (/ 2.0 (Math/sqrt 3.0)))]
     (gaussian bump-sigma (/ (max diameter (double minimum-active-diameter)) 2.0)))))

(defn rat-module-params
  "computeRatModuleParametersFromReadoutResolution."
  ([inverse-readout-resolution]
   (rat-module-params inverse-readout-resolution 1.0))
  ([inverse-readout-resolution enlarge-module-factor]
   (let [factor (double enlarge-module-factor)
         resolution (double inverse-readout-resolution)
         cells-per-axis (long (Math/ceil (* 2.0 resolution factor)))
         sigma (/ rat-bump-sigma factor)]
     {:cells-per-axis cells-per-axis
      :bump-sigma sigma
      :active-firing-rate (reliable-active-firing-rate
                           cells-per-axis sigma (/ 1.0 (* factor resolution)))})))

(defn- displacement-matrix
  "Converts a displacement in the frame into a displacement of phase."
  [^double scale ^double orientation]
  (let [third (/ Math/PI 3.0)
        a (* scale (Math/cos orientation))
        b (* scale (Math/cos (+ orientation third)))
        c (* scale (Math/sin orientation))
        d (* scale (Math/sin (+ orientation third)))
        det (- (* a d) (* b c))]
    [(/ d det) (/ (- b) det) (/ (- c) det) (/ a det)]))

(def ^:private no-cells (long-array 0))

(defn number-of-cells ^long [module]
  (let [n (long (:cells-per-axis module))] (* n n)))

(defn reset
  "Forget the position; what was learned stays."
  [module]
  (assoc module :bump-phases [] :active-cells no-cells :learning-cells no-cells
         :sensory-associated-cells no-cells :active-segments no-cells))

(defn make-module
  "One module. Required: :cells-per-axis, :scale (the size in the frame that
  the whole module covers), :orientation (radians), :anchor-input-size,
  :active-firing-rate and :bump-sigma."
  [opts]
  (let [{:keys [cells-per-axis scale orientation anchor-input-size seed]
         :as params} (merge default-params opts)
        n (long cells-per-axis)]
    (when-not (and (pos? n) (pos? (double scale)))
      (throw (ex-info "grid module needs cells and a positive scale"
                      {:cells-per-axis cells-per-axis :scale scale})))
    (reset (assoc params
                  :matrix (displacement-matrix (double scale) (double orientation))
                  :connections (conn/empty-connections
                                (* n n) (+ (long anchor-input-size)
                                           (long (:context-input-size params))))
                  :rng (rng/make-rng (long seed))))))

(defn- cell-phase [^long n ^long cell]
  [(/ (+ 0.5 (double (quot cell n))) (double n))
   (/ (+ 0.5 (double (rem cell n))) (double n))])

(defn- wrap ^double [^double x] (- x (Math/floor x)))

(defn- excitation-kernel
  "For every cell, one minus the product over bumps of the chance that the
  bump is not here. The distance from a bump to a cell on the tiled rhombus,
  with the scale normalized out, is the shortest of the four ways round."
  [^doubles bump-i ^doubles bump-j ^doubles out ^long n ^double sigma ^double height]
  (native [^doubles bump-i ^doubles bump-j ^doubles out ^long n ^double sigma ^double height]
    (let [bumps (alength bump-i)
          nd (double n)
          spread (* 2.0 sigma sigma)]
      (dotimes [a n]
        (dotimes [b n]
          (let [ci (/ (+ 0.5 (double a)) nd)
                cj (/ (+ 0.5 (double b)) nd)
                miss (loop [k 0 miss 1.0]
                       (if (< k bumps)
                         (let [di0 (- ci (aget bump-i k))
                               dj0 (- cj (aget bump-j k))
                               ;; phases lie in [0,1), so this wraps them
                               di (if (< di0 0.0) (+ di0 1.0) di0)
                               dj (if (< dj0 0.0) (+ dj0 1.0) dj0)
                               ei (- di 1.0)
                               ej (- dj 1.0)
                               x1 (+ di (* 0.5 dj)) y1 (* height dj)
                               x2 (+ di (* 0.5 ej)) y2 (* height ej)
                               x3 (+ ei (* 0.5 dj))
                               x4 (+ ei (* 0.5 ej))
                               d1 (+ (* x1 x1) (* y1 y1))
                               d2 (+ (* x2 x2) (* y2 y2))
                               d3 (+ (* x3 x3) (* y1 y1))
                               d4 (+ (* x4 x4) (* y2 y2))
                               m1 (if (< d1 d2) d1 d2)
                               m2 (if (< d3 d4) d3 d4)
                               d (if (< m1 m2) m1 m2)]
                           (recur (+ k 1)
                                  (* miss (- 1.0 (Math/exp (- (/ d spread)))))))
                         miss))]
            (aset out (+ (* a n) b) (- 1.0 miss))))))))

(defn cell-excitations
  "Firing rate of every cell. Overlapping bumps are independent chances of
  being right, so a cell's rate is one minus the product of the misses."
  ^doubles [module]
  (let [n (long (:cells-per-axis module))
        bumps (:bump-phases module)
        out (double-array (* n n))]
    (excitation-kernel (double-array (map first bumps)) (double-array (map second bumps))
                       out n (double (:bump-sigma module)) (/ (Math/sqrt 3.0) 2.0))
    out))

(defn- with-bumps [module bumps]
  (let [module (assoc module :bump-phases (vec bumps))]
    (if (empty? bumps)
      (assoc module :active-cells no-cells :learning-cells no-cells)
      (let [rates (cell-excitations module)
            top (reduce max 0.0 rates)
            where (fn [pred]
                    (long-array (filter #(pred (aget rates (long %)))
                                        (range (alength rates)))))]
        (assoc module
               :active-cells (where #(>= (double %) (double (:active-firing-rate module))))
               :learning-cells (where #(= (double %) (double top))))))))

(defn activate-random-location [module]
  (let [r (:rng module)
        i (rng/next-double! r)
        j (rng/next-double! r)]
    (with-bumps module [[i j]])))

(defn movement-compute
  "Path integration: shift every bump by a displacement [di dj] in the frame."
  [module [di dj]]
  (let [[a b c d] (:matrix module)
        di (double di) dj (double dj)
        pi (+ (* (double a) di) (* (double b) dj))
        pj (+ (* (double c) di) (* (double d) dj))
        shift (fn [x by]
                (wrap (/ (double (Math/round (* 1.0e9 (+ (double x) (double by)))))
                         1.0e9)))]
    (with-bumps module (mapv (fn [[i j]] [(shift i pi) (shift j pj)])
                             (:bump-phases module)))))

(defn- context-bits
  "The context numbered after the anchor input, or nil without one."
  [module context]
  (when (and (seq context) (pos? (long (:context-input-size module))))
    (let [offset (long (:anchor-input-size module))]
      (long-array (map #(+ offset (long %)) context)))))

(defn- in-context
  "Those of `segments` whose context part matches as well."
  ^longs [module ^longs segments context k]
  (if (or (nil? context) (zero? (alength segments)))
    segments
    (let [^longs overlaps (k (conn/segment-overlaps
                              (:connections module) segments context
                              (double (:connected-permanence module))))
          threshold (long (:context-threshold module))]
      (long-array (filter #(>= (aget overlaps (long %)) threshold) segments)))))

(defn- infer
  "Activate the positions this input was learned at, and no others. With a
  context, only the positions that belong to it."
  [module anchor-input context]
  (if (empty? anchor-input)
    module
    (let [connections (:connections module)
          overlaps (:connected (conn/activity connections (long-array anchor-input)
                                              (double (:connected-permanence module))))
          active (in-context module
                             (conn/indices-where overlaps (long (:activation-threshold module)))
                             (context-bits module context) :connected)
          cells (conn/map-segments-to-cells connections active)
          n (long (:cells-per-axis module))]
      (assoc (with-bumps module (mapv #(cell-phase n (long %)) cells))
             :active-segments active
             :sensory-associated-cells cells))))

(defn- max-new-synapses
  "How many synapses each learning segment may still grow."
  [module connections segments potential ^long n-input]
  (let [sample (long (:sample-size module))
        cap (long (:max-synapses-per-segment module))
        ^longs potential potential
        ^longs held (:seg-syn-count connections)]
    (into {}
          (for [s segments
                :let [s (long s)
                      wanted (if (= sample -1) n-input (- sample (aget potential s)))]]
            [s (max 0 (if (= cap -1) wanted (min wanted (- cap (aget held s)))))]))))

(defn- grow-context
  "Connect segments to a sample of the context they do not have yet."
  [module connections ^longs segments context]
  (if (or (nil? context) (zero? (alength segments)))
    connections
    (let [^longs present (:potential (conn/segment-overlaps connections segments context 0.0))
          sample (long (:context-sample-size module))]
      (conn/grow-synapses-to-sample
       connections (:rng module) segments context
       (into {} (map (fn [s] [s (max 0 (- sample (aget present (long s))))])) segments)
       (double (:initial-permanence module))))))

(defn- learn-segments [module connections segments ^longs input potential context]
  (if (zero? (alength ^longs segments))
    connections
    (let [active (if context (long-array (concat input context)) input)
          connections (conn/adjust-synapses
                       connections segments active
                       (double (:permanence-increment module))
                       (- (double (:permanence-decrement module))))
          connections (conn/grow-synapses-to-sample
                       connections (:rng module) segments input
                       (max-new-synapses module connections segments potential (alength input))
                       (double (:initial-permanence module)))]
      (grow-context module connections segments context))))

(defn- associate
  "Learn that this input is found at the current position."
  [module anchor-input context]
  (let [input (long-array anchor-input)
        context (context-bits module context)
        connections (:connections module)
        {:keys [connected potential]} (conn/activity
                                       connections input
                                       (double (:connected-permanence module)))
        active (in-context module
                           (conn/indices-where connected (long (:activation-threshold module)))
                           context :connected)
        matching (in-context module
                             (conn/indices-where potential (long (:learning-threshold module)))
                             context :potential)
        learning (:learning-cells module)
        with-active (set (conn/map-segments-to-cells connections active))
        remaining (long-array (remove with-active learning))
        with-match (set (conn/map-segments-to-cells
                         connections (conn/filter-segments-by-cell connections matching remaining)))
        best (conn/choose-best-segment-per-cell
              connections (long-array (filter with-match remaining)) matching potential)
        new-cells (long-array (remove with-match remaining))
        sample (long (:sample-size module))
        cap (long (:max-synapses-per-segment module))
        n-new (cond-> (alength input)
                (not= sample -1) (min sample)
                (not= cap -1) (min cap))
        reinforced (conn/filter-segments-by-cell connections active learning)
        connections (learn-segments module connections reinforced input potential context)
        connections (learn-segments module connections best input potential context)
        connections (if (and (pos? (alength new-cells)) (pos? (long n-new)))
                      (let [[connections ids]
                            (conn/create-and-grow-segments
                             connections (:rng module) new-cells input
                             (long n-new) (double (:initial-permanence module)))]
                        (grow-context module connections (long-array ids) context))
                      connections)]
    (assoc module :connections connections :active-segments active
           :sensory-associated-cells learning)))

(defn sensory-compute
  "Sense at the current position. When learning, `growth-candidates` become
  associated with it. Otherwise `anchor-input` decides where we can be.
  `context` holds the cells of the things this may be, if that is known."
  ([module anchor-input growth-candidates learn?]
   (sensory-compute module anchor-input growth-candidates learn? nil))
  ([module anchor-input growth-candidates learn? context]
   (if learn?
     (associate module growth-candidates context)
     (infer module anchor-input context))))
