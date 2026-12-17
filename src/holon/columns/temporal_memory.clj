(ns holon.columns.temporal-memory
  "Apical-tiebreak temporal memory, ported from htmresearch (Numenta,
  AGPL-3.0): htmresearch/algorithms/apical_tiebreak_temporal_memory.py.

  Two entry points, matching the Python classes:

  - `pair-memory`: ApicalTiebreakPairMemory. Basal and apical inputs are
    external bit sets; `compute` depolarizes from them, then activates the
    given columns and learns.
  - `sequence-memory`: ApicalTiebreakSequenceMemory. Basal input is the
    layer's own previous active cells; `compute` activates from the previous
    timestep's predictions, then depolarizes from the new active cells and the
    current apical input. `get-predicted-cells` is the prediction the model
    made for the current input (the previous timestep's prediction);
    `get-next-predicted-cells` is the prediction for the next input.

  Learning is the local Hebbian rule: active synapses on learning segments are
  reinforced, inactive ones depressed, matching segments in bursting columns
  are learned on, cells with the fewest segments are selected for new
  segments, and incorrect predictions are punished by
  `basal/predicted-segment-decrement`. Dead cells (fault injection via
  `kill-cells!`) lose their segments and take no part in activation or
  learning. TM and connection values are handles to mutable arrays (single
  owner, not snapshots): after compute/compute-pair/kill-cells! only the
  returned TM is valid; older TM/connection values must not be reused."
  (:require [holon.columns.connections :as conn]
            [holon.rng :as rng]))

(set! *unchecked-math* true)

(def default-params
  {:column-count 2048
   :basal-input-size 0
   :apical-input-size 0
   :cells-per-column 32
   :activation-threshold 13
   :reduced-basal-threshold 13
   :initial-permanence 0.21
   :connected-permanence 0.50
   :min-threshold 10
   :sample-size 20
   :permanence-increment 0.1
   :permanence-decrement 0.1
   :basal-predicted-segment-decrement 0.0
   :apical-predicted-segment-decrement 0.0
   :max-synapses-per-segment -1
   :seed 42
   :use-apical-tiebreak true
   :use-apical-modulation-basal-threshold true
   :mode :pair})

(defn- empty-activity
  []
  {:active-cells (long-array 0)
   :winner-cells (long-array 0)
   :predicted-cells (long-array 0)
   :predicted-active-cells (long-array 0)
   :active-basal-segments (long-array 0)
   :active-apical-segments (long-array 0)
   :matching-basal-segments (long-array 0)
   :matching-apical-segments (long-array 0)
   :basal-potential-overlaps (long-array 0)
   :apical-potential-overlaps (long-array 0)})

(defn- init-tm [mode opts]
  (let [p (merge default-params
                 {:mode mode}
                 (when (= mode :sequence)
                   {:basal-input-size nil})
                 opts)
        cc (long (:column-count p))
        cpc (long (:cells-per-column p))
        basal-size (if (= mode :sequence)
                     (* cc cpc)
                     (long (or (:basal-input-size p) 0)))
        p (assoc p :basal-input-size basal-size :apical-input-size (long (or (:apical-input-size p) 0)))
        tm (merge
            {:params p
             :rng (rng/make-rng (:seed p))
             :basal (conn/empty-connections (* cc cpc) basal-size)
             :apical (conn/empty-connections (* cc cpc) (long (or (:apical-input-size p) 0)))
             :dead #{}
             :zombie-permutation nil}
            (empty-activity))]
    (if (= mode :sequence)
      (assoc tm
             :prev-predicted-cells (long-array 0)
             :prev-apical-input (long-array 0)
             :prev-apical-growth-candidates (long-array 0))
      tm)))

(defn pair-memory
  "An ApicalTiebreakPairMemory with the given parameter overrides."
  ([] (pair-memory {}))
  ([opts] (init-tm :pair opts)))

(defn sequence-memory
  "An ApicalTiebreakSequenceMemory with the given parameter overrides.
  Basal input size is column-count * cells-per-column, as in htmresearch."
  ([] (sequence-memory {}))
  ([opts] (init-tm :sequence opts)))

(defn reset
  "Clear all cell and segment activity (learned connections stay)."
  [tm]
  (if (= :sequence (get-in tm [:params :mode]))
    (merge tm
           (empty-activity)
           {:prev-predicted-cells (long-array 0)
            :prev-apical-input (long-array 0)
            :prev-apical-growth-candidates (long-array 0)})
    (merge tm (empty-activity))))

;; --- helpers --------------------------------------------------------------------------------

(def ^:private long-array-class (Class/forName "[J"))

(defn- sorted-unique-longs
  "A sorted long-array of distinct bit indices. A long-array argument is
  assumed already sorted and unique and returned as is."
  ^longs [xs]
  (if (instance? long-array-class xs)
    xs
    (let [v (long-array (mapv long xs))]
      (java.util.Arrays/sort v)
      (let [n (alength v)
            out (long-array n)]
        (loop [i 0 k 0]
          (if (< i n)
            (let [x (aget v i)]
              (if (and (pos? k) (= x (aget out (dec k))))
                (recur (inc i) k)
                (do (aset out k x)
                    (recur (inc i) (inc k)))))
            (java.util.Arrays/copyOf out (int k))))))))

(defn- as-arr ^longs [xs]
  (if (instance? long-array-class xs) xs (sorted-unique-longs xs)))

(defn- arr->set [^longs xs]
  (set (vec xs)))

(defn- col-of [tm cell]
  (quot (long cell) (long (get-in tm [:params :cells-per-column]))))

(defn- param [tm k] (get-in tm [:params k]))

(defn- asize ^long [^longs a] (alength a))
(defn- agetl ^long [^longs a ^long i] (aget a i))

(defn- live-cells-in-columns
  "All cells in `columns`, excluding dead cells, sorted."
  ^longs [tm columns]
  (let [cpc (long (param tm :cells-per-column))
        dead (:dead tm)
        cells (vec (for [c columns
                         i (range cpc)
                         :let [cell (+ (* (long c) cpc) (long i))]
                         :when (not (contains? dead cell))]
                     cell))
        n (count cells)
        a (long-array n)]
    (dotimes [i n] (aset a i (long (nth cells i))))
    a))

(defn- sorted-intersection ^longs [^longs a ^longs b]
  (let [sb (arr->set b)
        out (filterv #(contains? sb (long %)) (vec a))]
    (sorted-unique-longs out)))

(defn- sorted-difference ^longs [^longs a ^longs b]
  (let [sb (arr->set b)
        out (filterv #(not (contains? sb (long %))) (vec a))]
    (sorted-unique-longs out)))

(defn- indices-of-cells
  "Segment ids from `seg-ids` whose cell is in cell set."
  ^longs [conn seg-ids cells]
  (conn/filter-segments-by-cell conn seg-ids cells))

;; --- depolarize -----------------------------------------------------------------------------

(defn depolarize-cells
  "Calculate predictions from `basal-input` and `apical-input` (collections or
  sorted long-arrays), as ApicalTiebreakTemporalMemory.depolarizeCells."
  [tm basal-input apical-input learn?]
  (let [basal-in (as-arr basal-input)
        apical-in (as-arr apical-input)
        cpc (long (param tm :cells-per-column))
        cp (double (param tm :connected-permanence))
        at (long (param tm :activation-threshold))
        rbt (long (param tm :reduced-basal-threshold))
        mt (long (param tm :min-threshold))
        use-tiebreak (boolean (param tm :use-apical-tiebreak))
        use-mod (boolean (param tm :use-apical-modulation-basal-threshold))
        ;; apical activity
        ap-act (conn/activity (:apical tm) apical-in cp)
        ap-pot (:potential ap-act)
        active-ap (conn/indices-where (:connected ap-act) at)
        matching-ap (conn/indices-where ap-pot mt)
        reduced-cells (if (or learn? (not use-mod))
                        (long-array 0)
                        (conn/map-segments-to-cells (:apical tm) active-ap))
        ;; basal activity
        bas-act (conn/activity (:basal tm) basal-in cp)
        bas-con (:connected bas-act)
        bas-pot (:potential bas-act)
        outright (conn/indices-where bas-con at)
        active-bas (if (and (not= rbt at) (pos? (asize reduced-cells)))
                     (let [n (asize bas-con)
                           red-set (arr->set reduced-cells)
                           cond? (fn [i]
                                   (and (>= (agetl bas-con i) rbt)
                                        (< (agetl bas-con i) at)))
                           segs (:basal tm)
                           cond-ids (filterv (fn [i]
                                               (and (cond? i)
                                                    (when-let [cell (conn/cell-of segs i)]
                                                      (contains? red-set cell))))
                                             (range n))]
                       (sorted-unique-longs (concat (vec outright) cond-ids)))
                     outright)
        matching-bas (conn/indices-where bas-pot mt)
        ;; predicted cells
        cells-for-basal (conn/map-segments-to-cells (:basal tm) active-bas)
        cells-for-apical (conn/map-segments-to-cells (:apical tm) active-ap)
        predicted (if use-tiebreak
                    (let [cbs (arr->set cells-for-basal)
                          cas (arr->set cells-for-apical)
                          fully (sort (filterv #(contains? cas (long %)) (vec cells-for-basal)))
                          fully-cols (set (map (fn [c] (quot (long c) cpc)) fully))
                          partly (filterv #(not (contains? cas (long %))) (vec cells-for-basal))
                          kept (filterv #(not (contains? fully-cols (quot (long %) cpc))) partly)
                          dead (:dead tm)]
                      (sorted-unique-longs
                       (concat (remove #(contains? dead (long %)) fully)
                               (remove #(contains? dead (long %)) kept))))
                    cells-for-basal)
        predicted (if (seq (:dead tm))
                    (let [dead (:dead tm)]
                      (sorted-unique-longs (remove #(contains? dead (long %)) (vec predicted))))
                    predicted)]
    (assoc tm
           :predicted-cells predicted
           :active-basal-segments active-bas
           :active-apical-segments active-ap
           :matching-basal-segments matching-bas
           :matching-apical-segments matching-ap
           :basal-potential-overlaps bas-pot
           :apical-potential-overlaps ap-pot)))

;; --- learning helpers -----------------------------------------------------------------------

(defn- learn-existing-segments
  "ApicalTiebreakTemporalMemory._learn: adjust permanences and grow synapses
  on existing learning segments up to sample-size / max-synapses-per-segment."
  [tm conn-key seg-ids reinforce-input growth-input overlaps learn?]
  (if (or (not learn?) (zero? (asize seg-ids)))
    tm
    (let [conn (get tm conn-key)
          inc (double (param tm :permanence-increment))
          dec (double (param tm :permanence-decrement))
          sample-size (long (param tm :sample-size))
          max-syn (long (param tm :max-synapses-per-segment))
          initial (double (param tm :initial-permanence))
          n-growth (count (vec growth-input))
          ;; adjust first: destroyed zero-permanence synapses free capacity for
          ;; growth in the same learning step (as in SparseMatrixConnections)
          conn (conn/adjust-synapses conn seg-ids reinforce-input inc (- dec))
          max-news (reduce (fn [m id]
                             (let [id (long id)
                                   pot (agetl overlaps id)
                                   base (if (= sample-size -1)
                                          n-growth
                                          (- sample-size pot))
                                   cnt (or (get (conn/map-segments-to-synapse-counts conn [id]) id) 0)
                                   reach (if (= max-syn -1)
                                           base
                                           (min base (- max-syn cnt)))]
                               (assoc m id (max 0 (long reach)))))
                           {} seg-ids)
          conn (conn/grow-synapses-to-sample conn (:rng tm) seg-ids growth-input max-news initial)]
      (assoc tm conn-key conn))))

(defn- learn-on-new-segments
  "ApicalTiebreakTemporalMemory._learnOnNewSegments: create a segment on each
  cell and grow up to sample-size synapses to growth candidates."
  [tm conn-key new-cells growth-input learn?]
  (if (or (not learn?)
          (zero? (asize growth-input))
          (zero? (asize new-cells)))
    tm
    (let [conn (get tm conn-key)
          sample-size (long (param tm :sample-size))
          max-syn (long (param tm :max-synapses-per-segment))
          initial (double (param tm :initial-permanence))
          num-new (count (vec growth-input))
          num-new (if (= sample-size -1) num-new (min num-new sample-size))
          num-new (if (= max-syn -1) num-new (min num-new max-syn))
          [conn _] (conn/create-and-grow-segments conn (:rng tm) new-cells growth-input (max 0 num-new) initial)]
      (assoc tm conn-key conn))))

;; --- activate -------------------------------------------------------------------------------

(defn activate-cells
  "Activate cells in `active-columns` from the predictions in `tm` (set by
  the last depolarize), learn, and update the active/winner cells.

  Inputs are the same six candidates as htmresearch's activateCells:
  basal/apical reinforce and growth candidates are sorted arrays/collections
  of input bits."
  [tm active-columns basal-reinforce apical-reinforce basal-growth apical-growth learn?]
  (let [active-cols (as-arr active-columns)
        basal-rein (as-arr basal-reinforce)
        apical-rein (as-arr apical-reinforce)
        basal-growth (as-arr basal-growth)
        apical-growth (as-arr apical-growth)
        cpc (long (param tm :cells-per-column))
        dead (:dead tm)
        active-col-set (arr->set active-cols)
        predicted (:predicted-cells tm)
        ;; correctly predicted cells: predicted cells whose column is active
        correct (sorted-unique-longs
                 (filter (fn [cell] (contains? active-col-set (quot (long cell) cpc)))
                         (vec predicted)))
        predicted-cols (set (map (fn [cell] (quot (long cell) cpc)) (vec predicted)))
        bursting (sorted-unique-longs
                  (filter (fn [col] (not (contains? predicted-cols (long col)))) (vec active-cols)))
        new-active (sorted-unique-longs
                    (concat (vec correct) (vec (live-cells-in-columns tm bursting))))
        ;; --- basal learning calculation ---
        active-bas-segs (:active-basal-segments tm)
        matching-bas-segs (:matching-basal-segments tm)
        basal-pot-overlaps (:basal-potential-overlaps tm)
        learning-active-bas (if (zero? (asize active-bas-segs))
                              (long-array 0)
                              (indices-of-cells (:basal tm) active-bas-segs correct))
        cells-for-matching-bas (conn/map-segments-to-cells (:basal tm) matching-bas-segs)
        matching-cell-set (arr->set cells-for-matching-bas)
        bursting-set (arr->set bursting)
        matching-cells-in-bursting
        (sorted-unique-longs
         (filter (fn [cell] (contains? bursting-set (quot (long cell) cpc)))
                 (vec cells-for-matching-bas)))
        matching-cols (set (map (fn [c] (quot (long c) cpc)) (vec cells-for-matching-bas)))
        bursting-with-no-match
        (sorted-unique-longs (filter (fn [col] (not (contains? matching-cols (long col)))) (vec bursting)))
        learning-matching-bas (conn/choose-best-segment-per-column
                               (:basal tm) matching-cells-in-bursting matching-bas-segs basal-pot-overlaps cpc)
        new-basal-cells (conn/cells-with-fewest-segments
                         (:basal tm) (:rng tm) bursting-with-no-match cpc dead)
        cells-of-learning-matching-bas (conn/map-segments-to-cells (:basal tm) learning-matching-bas)
        learning-cells (sorted-unique-longs
                        (concat (vec correct)
                                (vec cells-of-learning-matching-bas)
                                (vec new-basal-cells)))
        basal-to-punish (if (zero? (asize matching-bas-segs))
                          (long-array 0)
                          (let [segs (:basal tm)]
                            (sorted-unique-longs
                             (filter (fn [id]
                                       (when-let [cell (conn/cell-of segs id)]
                                         (not (contains? active-col-set (quot (long cell) cpc)))))
                                     (vec matching-bas-segs)))))
        ;; --- apical learning calculation ---
        active-ap-segs (:active-apical-segments tm)
        matching-ap-segs (:matching-apical-segments tm)
        apical-pot-overlaps (:apical-potential-overlaps tm)
        learning-active-ap (if (zero? (asize active-ap-segs))
                             (long-array 0)
                             (indices-of-cells (:apical tm) active-ap-segs learning-cells))
        cells-with-active-ap (conn/map-segments-to-cells (:apical tm) learning-active-ap)
        learning-cells-without-active-ap (sorted-difference learning-cells cells-with-active-ap)
        cells-for-matching-ap (conn/map-segments-to-cells (:apical tm) matching-ap-segs)
        learning-cells-with-matching-ap (sorted-intersection learning-cells-without-active-ap cells-for-matching-ap)
        learning-matching-ap (conn/choose-best-segment-per-cell
                              (:apical tm) learning-cells-with-matching-ap matching-ap-segs apical-pot-overlaps)
        new-apical-cells (sorted-difference learning-cells-without-active-ap cells-for-matching-ap)
        apical-to-punish (if (zero? (asize matching-ap-segs))
                           (long-array 0)
                           (let [segs (:apical tm)]
                             (sorted-unique-longs
                              (filter (fn [id]
                                        (when-let [cell (conn/cell-of segs id)]
                                          (not (contains? active-col-set (quot (long cell) cpc)))))
                                      (vec matching-ap-segs)))))
        tm' (if learn?
              (-> tm
                  (learn-existing-segments :basal learning-active-bas basal-rein basal-growth basal-pot-overlaps true)
                  (learn-existing-segments :basal learning-matching-bas basal-rein basal-growth basal-pot-overlaps true)
                  (learn-existing-segments :apical learning-active-ap apical-rein apical-growth apical-pot-overlaps true)
                  (learn-existing-segments :apical learning-matching-ap apical-rein apical-growth apical-pot-overlaps true))
              tm)
        basal-dec (double (param tm :basal-predicted-segment-decrement))
        apical-dec (double (param tm :apical-predicted-segment-decrement))
        tm' (if (and learn? (not (zero? basal-dec)) (pos? (asize basal-to-punish)))
              (update tm' :basal conn/adjust-active-synapses basal-to-punish basal-rein (- basal-dec))
              tm')
        tm' (if (and learn? (not (zero? apical-dec)) (pos? (asize apical-to-punish)))
              (update tm' :apical conn/adjust-active-synapses apical-to-punish apical-rein (- apical-dec))
              tm')
        tm' (learn-on-new-segments tm' :basal new-basal-cells basal-growth learn?)
        tm' (learn-on-new-segments tm' :apical new-apical-cells apical-growth learn?)]
    (assoc tm'
           :active-cells new-active
           :winner-cells learning-cells
           :predicted-active-cells correct)))

;; --- compute --------------------------------------------------------------------------------

(defn compute-pair
  "One timestep of the pair memory: depolarize from basal/apical input, then
  activate active-columns and learn. Growth candidates default to the inputs."
  ([tm active-columns basal-input apical-input learn?]
   (compute-pair tm active-columns basal-input apical-input nil nil learn?))
  ([tm active-columns basal-input apical-input basal-growth apical-growth learn?]
   (let [basal-in (as-arr basal-input)
         apical-in (as-arr apical-input)
         basal-growth (if (nil? basal-growth) basal-in (as-arr basal-growth))
         apical-growth (if (nil? apical-growth) apical-in (as-arr apical-growth))
         tm (depolarize-cells tm basal-in apical-in learn?)]
     (activate-cells tm active-columns basal-in apical-in basal-growth apical-growth learn?))))

(defn compute
  "One timestep of the sequence memory: activate active-columns using the
  previous step's predictions, then depolarize from the new active cells and
  the current apical input (and remember apical input for next learning)."
  ([tm active-columns] (compute tm active-columns (long-array 0) nil true))
  ([tm active-columns apical-input] (compute tm active-columns apical-input nil true))
  ([tm active-columns apical-input apical-growth learn?]
   (let [active-cols (as-arr active-columns)
         apical-in (as-arr apical-input)
         apical-growth (if (nil? apical-growth) apical-in (as-arr apical-growth))
         prev-predicted (:predicted-cells tm)
         tm (assoc tm :prev-predicted-cells prev-predicted)
         tm (activate-cells tm active-cols
                             (:active-cells tm)
                             (:prev-apical-input tm)
                             (:winner-cells tm)
                             (:prev-apical-growth-candidates tm)
                             learn?)
         tm (depolarize-cells tm (:active-cells tm) apical-in learn?)]
     (assoc tm
            :prev-apical-input apical-in
            :prev-apical-growth-candidates apical-growth))))

;; --- getters --------------------------------------------------------------------------------

(defn get-active-cells [tm] (:active-cells tm))
(defn get-winner-cells [tm] (:winner-cells tm))
(defn get-predicted-active-cells [tm] (:predicted-active-cells tm))

(defn get-predicted-cells
  "Pair: the current predictions. Sequence: the prediction made for the
  current timestep (the previous timestep's prediction)."
  [tm]
  (if (= :sequence (get-in tm [:params :mode]))
    (:prev-predicted-cells tm)
    (:predicted-cells tm)))

(defn get-next-predicted-cells
  "Sequence memory: the prediction for the next timestep."
  [tm]
  (if (= :sequence (get-in tm [:params :mode]))
    (:predicted-cells tm)
    (:predicted-cells tm)))

(defn get-active-basal-segments [tm] (:active-basal-segments tm))
(defn get-active-apical-segments [tm] (:active-apical-segments tm))
(defn get-matching-basal-segments [tm] (:matching-basal-segments tm))
(defn get-matching-apical-segments [tm] (:matching-apical-segments tm))

(defn get-basal-predicted-cells [tm]
  (conn/map-segments-to-cells (:basal tm) (:active-basal-segments tm)))

(defn get-apical-predicted-cells [tm]
  (conn/map-segments-to-cells (:apical tm) (:active-apical-segments tm)))

(defn get-next-basal-predicted-cells [tm] (get-basal-predicted-cells tm))
(defn get-next-apical-predicted-cells [tm] (get-apical-predicted-cells tm))

(defn number-of-columns [tm] (long (param tm :column-count)))
(defn number-of-cells [tm] (* (number-of-columns tm) (long (param tm :cells-per-column))))
(defn get-cells-per-column [tm] (long (param tm :cells-per-column)))

;; --- fault tolerance ------------------------------------------------------------------------

(defn- filter-activity-for-dead [tm dead]
  (let [alive? (fn [cell] (not (contains? dead (long cell))))
        filter-arr (fn [^longs a]
                     (let [v (filterv alive? (vec a))
                           out (long-array (count v))]
                       (dotimes [i (count v)] (aset out i (long (nth v i))))
                       out))]
    (-> tm
        (update :active-cells filter-arr)
        (update :winner-cells filter-arr)
        (update :predicted-cells filter-arr)
        (update :predicted-active-cells filter-arr)
        (cond-> (= :sequence (get-in tm [:params :mode]))
          (update :prev-predicted-cells filter-arr)))))

(defn kill-cells!
  "Fault injection (htmresearch FaultyTemporalMemory.killCells): consider
  `percent` of all cells dead, using a fixed shuffled permutation created on
  the first call. Dead cells lose all segments and take no part in
  activation, prediction, or learning. Mutates the shared connection arrays;
  only the returned TM is valid afterwards (older TM/connection values are
  invalid and unsupported)."
  [tm percent]
  (let [n (number-of-cells tm)
        k (long (Math/round (* (double percent) (double n))))
        rng (:rng tm)
        perm (or (:zombie-permutation tm) (rng/permutation rng n))
        k (max 0 (min n k))
        dead (set (take k (vec perm)))
        tm (assoc tm :zombie-permutation perm :dead dead)
        ;; destroy segments of every dead cell in both connection matrices
        basal (conn/destroy-segments-for-cells (:basal tm) dead)
        apical (conn/destroy-segments-for-cells (:apical tm) dead)]
    (-> tm
        (assoc :basal basal :apical apical)
        (filter-activity-for-dead dead))))
