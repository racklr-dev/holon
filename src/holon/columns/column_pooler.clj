(ns holon.columns.column-pooler
  "Recognize an object or place from what is found in it.

  A direct port of ColumnPooler from htmresearch
  (htmresearch/algorithms/column_pooler.py, Numenta, AGPL-3.0). Each learned
  thing has its own small set of cells, which stays active while its features
  are sensed one after another. A feature activates the cells of everything it
  was learned on, so an ambiguous one activates several sets at once. The next
  features, and lateral votes from other columns, keep the sets that agree.

  Every cell has one proximal segment, for features, and one distal segment
  for each lateral source, including the layer itself.

  Differences from the original: segments are looked up with
  `connections/recall`, so the work follows the matches instead of the number
  of cells, and ties are broken by cell number.

  Learning changes the connection arrays in place: use the returned pooler,
  or copy it first with `arrays/clone-value` to keep the old one."
  (:require [clojure.set :as set]
            [holon.columns.connections :as conn]
            [holon.rng :as rng]))

(set! *unchecked-math* true)

(def default-params
  {:lateral-widths []
   :cell-count 4096
   :sdr-size 40
   :online-learning? false
   ;; more active cells than max: unsure what this is, so nothing is learned
   ;; fewer than min: not a known thing, so a new one is started
   :max-sdr-size nil
   :min-sdr-size nil
   :proximal {:permanence-increment 0.1 :permanence-decrement 0.001
              :initial-permanence 0.6 :connected-permanence 0.5
              :sample-size 20 :threshold 10}
   :distal {:permanence-increment 0.1 :permanence-decrement 0.001
            :initial-permanence 0.6 :connected-permanence 0.5
            :sample-size 20 :threshold 13}
   :predicted-inhibition-threshold 20
   :inertia-factor 1.0
   :seed 42})

(defn- make-synapses [^long cells ^long width]
  (let [c (conn/empty-connections cells width)]
    {:connections c :segment-of {} :scratch (conn/recall-scratch c)}))

(defn make-pooler
  "`:input-width` is the number of feature bits. `:lateral-widths` has the
  number of bits of each lateral input."
  [{:keys [input-width] :as params}]
  (let [p (-> (merge default-params params)
              (assoc :proximal (merge (:proximal default-params) (:proximal params))
                     :distal (merge (:distal default-params) (:distal params))))
        size (:sdr-size p)
        p (-> p (update :max-sdr-size #(or % size)) (update :min-sdr-size #(or % size)))
        cells (:cell-count p)]
    (when-not (and (pos-int? input-width) (pos-int? size) (<= size cells)
                   (<= (:min-sdr-size p) size (:max-sdr-size p)))
      (throw (ex-info "invalid column pooler sizes"
                      (select-keys p [:input-width :cell-count :sdr-size
                                      :min-sdr-size :max-sdr-size]))))
    {:params p
     :rng (rng/make-rng (:seed p))
     :active-cells []
     :features (make-synapses cells input-width)
     :internal (make-synapses cells cells)
     :lateral (mapv #(make-synapses cells %) (:lateral-widths p))}))

(defn reset
  "Forget what is being sensed. When learning, the next input starts a new thing."
  [pooler]
  (assoc pooler :active-cells []))

(defn- supported-cells
  "Cells whose segment gets at least the threshold of connected active input."
  [{:keys [connections scratch]} input {:keys [connected-permanence threshold]}]
  (if (empty? input)
    []
    (let [{:keys [segments]} (conn/recall connections scratch (long-array input)
                                          connected-permanence threshold)]
      (vec (conn/map-segments-to-cells connections segments)))))

(defn- lateral-inputs [pooler inputs]
  (let [n (count (:lateral pooler))]
    (when (> (count inputs) n)
      (throw (ex-info "more lateral inputs than :lateral-widths"
                      {:inputs (count inputs) :lateral-widths n})))
    (take n (concat inputs (repeat [])))))

(defn- lateral-votes
  "Cell -> number of its distal segments that are active."
  [pooler inputs]
  (let [distal (get-in pooler [:params :distal])]
    (frequencies
     (mapcat #(supported-cells %1 %2 distal)
             (cons (:internal pooler) (:lateral pooler))
             (cons (:active-cells pooler) (lateral-inputs pooler inputs))))))

(defn- add-by-votes
  "Add cells to `chosen` in groups with equally many votes, most votes first,
  until there are `size`. Groups below `least` votes are left out."
  [chosen cells votes ^long least ^long size]
  (let [groups (into (sorted-map-by >) (group-by #(long (votes % 0)) cells))]
    (reduce (fn [chosen [n group]]
              (if (or (< (long n) least) (>= (count chosen) size))
                (reduced chosen)
                (into chosen group)))
            chosen groups)))

(defn- infer [pooler input lateral]
  (let [{:keys [proximal inertia-factor]} (:params pooler)
        size (long (get-in pooler [:params :sdr-size]))
        previous (:active-cells pooler)
        sensed (supported-cells (:features pooler) input proximal)
        votes (lateral-votes pooler lateral)
        ;; what is sensed and expected
        chosen (add-by-votes (sorted-set) sensed votes 1 size)
        ;; then what was active before, since it does not go away unsensed
        kept (->> (remove chosen previous)
                  (sort-by (fn [c] [(- (long (votes c 0))) c]))
                  (take (long (* (double inertia-factor)
                                 (count (remove chosen previous))))))
        chosen (if (< (count chosen) size)
                 (add-by-votes chosen kept votes 0 size)
                 chosen)
        ;; then what is sensed but not expected: all of it when nothing else
        ;; was found, less the closer we are to a full set
        missing (- size (count chosen))
        unexpected (vec (remove chosen sensed))
        n (min (count unexpected)
               (max missing (quot (* (count unexpected) missing) size)))
        chosen (cond
                 (<= missing 0) chosen
                 (< n (count unexpected)) (into chosen (rng/sample-vector (:rng pooler) unexpected n))
                 :else (into chosen unexpected))]
    (assoc pooler :active-cells (vec chosen))))

(defn- learn-synapses
  "On the segment of every cell: strengthen synapses to active input, weaken
  the others, and grow new ones up to the sample size."
  [{:keys [segment-of] :as synapses} rng cells input growth
   {:keys [permanence-increment permanence-decrement initial-permanence sample-size]}]
  (let [missing (vec (remove segment-of cells))
        [c ids] (if (or (empty? missing) (empty? growth))
                  [(:connections synapses) []]
                  (conn/create-segments (:connections synapses) missing))
        segment-of (into segment-of (map vector missing (vec ids)))
        segments (long-array (sort (keep segment-of cells)))]
    (if (zero? (alength segments))
      synapses
      (let [input (long-array input)
            all? (= -1 (long sample-size))
            c (conn/adjust-synapses c segments input (double permanence-increment)
                                    (- (double permanence-decrement)))
            ^longs present (:potential (conn/segment-overlaps c segments input 0.0))
            growth (long-array (if all? input growth))
            wanted (into {} (map (fn [s]
                                   [s (if all?
                                        (alength growth)
                                        (max 0 (- (long sample-size) (aget present (long s)))))]))
                         (vec segments))]
        {:connections (if (zero? (alength growth))
                        c
                        (conn/grow-synapses-to-sample c rng segments growth wanted
                                                      (double initial-permanence)))
         :segment-of segment-of
         :scratch (conn/recall-scratch c (:scratch synapses))}))))

(defn- learn [pooler input lateral growth]
  (let [{:keys [min-sdr-size max-sdr-size sdr-size cell-count proximal distal]} (:params pooler)
        previous (:active-cells pooler)
        r (:rng pooler)
        cells (if (< (count previous) (long min-sdr-size))
                (vec (sort (rng/sample-indices r cell-count sdr-size)))
                previous)
        pooler (assoc pooler :active-cells cells)]
    (if (or (> (count cells) (long max-sdr-size)) (empty? input))
      pooler
      (-> pooler
          (update :features learn-synapses r cells input growth proximal)
          (assoc :lateral (mapv #(learn-synapses %1 r cells %2 %2 distal)
                                (:lateral pooler) (lateral-inputs pooler lateral)))
          (update :internal learn-synapses r cells previous previous distal)))))

(defn compute
  "One step. `:input` is the sorted active feature bits and `:lateral` a
  collection of sorted active bits per lateral source. When learning,
  `:growth-candidates` limits which input bits may be connected, and
  `:predicted` (online learning only) is what the feature layer predicted."
  [pooler {:keys [input lateral growth-candidates predicted learn?]
           :or {learn? true}}]
  (let [input (vec input)
        growth (vec (or growth-candidates input))
        {:keys [online-learning? predicted-inhibition-threshold
                min-sdr-size max-sdr-size]} (:params pooler)]
    (cond
      (not learn?) (infer pooler input lateral)
      (not online-learning?) (learn pooler input lateral growth)
      (> (count predicted) (long predicted-inhibition-threshold))
      (let [expected (filterv (set predicted) input)]
        (-> pooler (infer expected lateral) (learn expected lateral growth)))
      ;; not sure yet what this is: recognize before learning
      (not (<= (long min-sdr-size) (count (:active-cells pooler)) (long max-sdr-size)))
      (-> pooler (infer input lateral) (learn input lateral growth))
      :else (learn pooler input lateral growth))))

(defn active-cells
  "The sorted cells of everything this could be."
  [pooler]
  (:active-cells pooler))

(defn expected
  "The cells that lateral inputs alone point to: what can be expected before
  anything is sensed."
  [pooler lateral]
  (let [distal (get-in pooler [:params :distal])]
    (vec (into (sorted-set)
               (mapcat #(supported-cells %1 %2 distal)
                       (:lateral pooler) (lateral-inputs pooler lateral))))))

(defn recognized?
  "Whether enough cells are active for at least one known thing. An unknown
  input can still reach a few cells, because things share cells."
  [pooler]
  (<= (long (get-in pooler [:params :min-sdr-size])) (count (:active-cells pooler))))

(defn overlap
  "Share of a known thing's `cells` that is active now."
  ^double [pooler cells]
  (/ (double (count (set/intersection (set cells) (set (:active-cells pooler)))))
     (double (max 1 (count cells)))))
