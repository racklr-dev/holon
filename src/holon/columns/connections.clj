(ns holon.columns.connections
  "Dendritic segments and synapses, modelled on NuPIC's
  SparseMatrixConnections as used by htmresearch's
  ApicalTiebreakTemporalMemory (AGPL-3.0).

  Performance rewrite: segments and synapses live in flat primitive arrays
  rather than persistent maps, and the per-timestep overlap computation is a
  jolt.native region (compiled to C by `jolt build`, JIT-compiled in dev):

    segment id -> cell        : seg-cell[seg] (-1 once destroyed)
    segment id -> synapse list: seg-head[seg], linked through syn-next
    synapse e                 : syn-pre[e], syn-perm[e], syn-next[e]

  Ownership contract: a connection value is a handle to mutable arrays, not
  a snapshot. After any mutating call (create-segments, destroy-segment(s),
  adjust-synapses, adjust-active-synapses, grow-synapses-to-sample,
  create-and-grow-segments) only the returned value is valid; retained older
  values are invalid and must not be read or passed back in. Arrays alias
  between values until a capacity growth forks them, after which older maps
  freeze at a mid-state rather than representing a consistent snapshot.
  Activity scratch (active-input mask and stamp) is also kept in the
  connection value. Stale connection values are unsupported; kernel index
  guards exist only to avoid undefined reads on corrupt/stale input."
  (:require [holon.rng :as rng]
            [jolt.native :refer [native]]))

(set! *unchecked-math* true)

(defn- f32
  "Round a double to the nearest float32 value, matching the Real32 storage
  and arithmetic of nupic.core's SparseMatrixConnections."
  ^double [^double x]
  (double (float x)))

(defn empty-connections
  "A new connection set. `num-cells` is the number of cells that can own
  segments; `input-size` is the number of presynaptic input bits."
  [^long num-cells ^long input-size]
  (let [seg-cap 64
        syn-cap 1024]
    {:num-cells num-cells
     :input-size input-size
     :mask (long-array (max 1 input-size))
     :stamp (long-array [0])
     :seg-cap seg-cap
     :seg-count 0
     :seg-cell (long-array seg-cap)
     :seg-head (long-array seg-cap)
     :seg-syn-count (long-array seg-cap)
     :syn-cap syn-cap
     :syn-count 0
     :syn-pre (long-array syn-cap)
     :syn-perm (double-array syn-cap)
     :syn-next (long-array syn-cap)
     :syn-seg (long-array syn-cap)
     :syn-pre-next (long-array syn-cap)
     :syn-free-head (long-array [-1])
     :pre-head (let [a (long-array (max 1 input-size))]
                 (java.util.Arrays/fill a -1)
                 a)
     :cell-seg-count (long-array num-cells)}))

;; --- capacity growth ------------------------------------------------------------------------

(defn- copy-longs ^longs [^longs a ^long n]
  (let [b (long-array n)]
    (System/arraycopy a 0 b 0 (alength a))
    b))

(defn- copy-doubles ^doubles [^doubles a ^long n]
  (let [b (double-array n)]
    (System/arraycopy a 0 b 0 (alength a))
    b))

(defn- ensure-seg-capacity [conn ^long needed]
  (if (<= needed (long (:seg-cap conn)))
    conn
    (let [new-cap (loop [c (long (:seg-cap conn))]
                    (if (< c needed) (recur (* 2 c)) c))]
      (assoc conn
             :seg-cap new-cap
             :seg-cell (copy-longs (:seg-cell conn) new-cap)
             :seg-head (copy-longs (:seg-head conn) new-cap)
             :seg-syn-count (copy-longs (:seg-syn-count conn) new-cap)))))

(defn- ensure-syn-capacity [conn ^long needed]
  (if (<= needed (long (:syn-cap conn)))
    conn
    (let [new-cap (loop [c (long (:syn-cap conn))]
                    (if (< c needed) (recur (* 2 c)) c))]
      (assoc conn
             :syn-cap new-cap
             :syn-pre (copy-longs (:syn-pre conn) new-cap)
             :syn-perm (copy-doubles (:syn-perm conn) new-cap)
             :syn-next (copy-longs (:syn-next conn) new-cap)
             :syn-seg (copy-longs (:syn-seg conn) new-cap)
             :syn-pre-next (copy-longs (:syn-pre-next conn) new-cap)))))

;; --- active-input mask ----------------------------------------------------------------------

(defn- mark-active-kernel [^longs mask ^longs active ^long stamp]
  (native [^longs mask ^longs active ^long stamp]
    (do
      (let [n (alength active)
            m (alength mask)]
        (loop [i 0]
          (if (< i n)
            (let [b (aget active i)]
              (if (and (>= b 0) (< b m))
                (do (aset mask b stamp) (recur (+ i 1)))
                (recur (+ i 1))))
            nil)))
      nil)))

(defn- mark-active!
  "Stamp every bit in `active-input` (a sorted long-array) in the mask.
  Returns the new stamp; zeros are not in any active input."
  ^long [conn ^longs active-input]
  (let [^longs st (:stamp conn)
        stamp (inc (aget st 0))
        _ (aset st 0 stamp)]
    (when (pos? (alength active-input))
      (mark-active-kernel (:mask conn) active-input stamp))
    stamp))

;; --- segment and synapse queries ------------------------------------------------------------

(defn cell-of [conn id]
  (let [c (aget ^longs (:seg-cell conn) (long id))]
    (when (>= c 0) c)))

(defn create-segments
  "Create an empty segment on each cell. Mutates arrays in `conn`; returns
  [conn' new-segment-ids], and only the returned map is valid afterwards."
  [conn cells]
  (let [cells (vec cells)
        k (count cells)
        start (long (:seg-count conn))
        conn (ensure-seg-capacity conn (+ start k))
        ^longs sc (:seg-cell conn)
        ^longs sh (:seg-head conn)
        ^longs ssc (:seg-syn-count conn)
        ^longs csc (:cell-seg-count conn)
        ids (long-array k)]
    (dotimes [i k]
      (let [id (+ start i)
            cell (long (nth cells i))]
        (aset ids i id)
        (aset sc id cell)
        (aset sh id -1)
        (aset ssc id 0)
        (aset csc cell (+ (aget csc cell) 1))))
    [(assoc conn :seg-count (+ start k)) ids]))

(defn- remove-synapse!
  "Destroy synapse `e`: unlink it from its presynaptic posting list, mark it
  dead, and push it on the free list."
  [^longs phead ^longs sp ^longs spn ^longs sn ^longs sseg ^doubles sper ^longs fh ^long e]
  (aset sseg e -1)
  (aset sper e 0.0)
  (let [pre (aget sp e)]
    (when (and (>= pre 0) (< pre (alength phead)))
      (loop [cur (aget phead pre) prev -1]
        (when (>= cur 0)
          (if (= cur e)
            (if (neg? prev)
              (aset phead pre (aget spn cur))
              (aset spn prev (aget spn cur)))
            (recur (aget spn cur) cur))))))
  (aset spn e -1)
  (let [prev-free (aget fh 0)]
    (aset sn e prev-free)
    (aset fh 0 e)))

(defn destroy-segment
  "Destroy segment `id`. Mutates arrays in `conn`; only the returned value is
  valid afterwards."
  [conn id]
  (let [id (long id)
        ^longs sc (:seg-cell conn)
        ^longs sh (:seg-head conn)
        ^longs sn (:syn-next conn)
        ^longs sp (:syn-pre conn)
        ^longs spn (:syn-pre-next conn)
        ^longs phead (:pre-head conn)
        ^longs sseg (:syn-seg conn)
        ^doubles sper (:syn-perm conn)
        ^longs fh (:syn-free-head conn)
        ^longs ssc (:seg-syn-count conn)
        ^longs csc (:cell-seg-count conn)
        c (aget sc id)]
    (when (>= c 0)
      (loop [e (aget sh id)]
        (when (>= e 0)
          (let [next-e (aget sn e)]
            (remove-synapse! phead sp spn sn sseg sper fh e)
            (recur next-e))))
      (aset ssc id 0)
      (aset sc id -1)
      (aset sh id -1)
      (when (< c (alength csc))
        (aset csc c (dec (aget csc c)))))
    conn))

(defn destroy-segments-for-cells
  "Destroy every segment belonging to a cell in `dead` (bulk scan). Mutates
  arrays in `conn`; only the returned value is valid afterwards."
  [conn dead]
  (if (empty? dead)
    conn
    (let [dead (set (map long dead))
          n (long (:seg-count conn))
          ^longs sc (:seg-cell conn)]
      (loop [i 0]
        (when (< i n)
          (let [c (aget sc i)]
            (when (and (>= c 0) (contains? dead c))
              (destroy-segment conn i)))
          (recur (inc i))))
      conn)))

;; --- overlap computation (native region) ----------------------------------------------------

(defn- activity-kernel
  "Posting-list overlap kernel (like SparseMatrixConnections' sparse
  active-input multiply). For each active presynaptic bit b, walk every
  synapse e in b's posting list (pre-head[b], syn-pre-next[e]); add to
  pot[syn-seg[e]] and, when perm >= cp, to con[syn-seg[e]]. Destroyed
  segments (seg-cell < 0) are skipped."
  [^longs pre-head ^longs syn-pre-next ^longs syn-seg ^longs seg-cell ^doubles syn-perm
   ^longs active ^longs pot ^longs con ^double cp ^long n ^long syn-n ^long seg-n]
  (native [^longs pre-head ^longs syn-pre-next ^longs syn-seg ^longs seg-cell ^doubles syn-perm
           ^longs active ^longs pot ^longs con ^double cp ^long n ^long syn-n ^long seg-n]
    (do
      (let [na (alength active)
            m (alength pre-head)]
        (loop [i 0]
          (if (< i na)
            (do
              (let [b (aget active i)]
                (if (and (>= b 0) (< b m))
                  (loop [e (aget pre-head b)]
                    (if (and (>= e 0) (< e syn-n))
                      (let [s (aget syn-seg e)]
                        (if (and (>= s 0) (< s n) (< s seg-n) (>= (aget seg-cell s) 0))
                          (do
                            (aset pot s (+ (aget pot s) 1))
                            (if (>= (aget syn-perm e) cp)
                              (aset con s (+ (aget con s) 1)))
                            (recur (aget syn-pre-next e)))
                          (recur (aget syn-pre-next e))))
                      nil))
                  nil))
              (recur (+ i 1)))
            nil)))
      nil)))

(defn activity
  "Active-synapse overlaps for every segment against `active-input` (a sorted
  long-array of input bit indices).

  Returns {:potential long-array :connected long-array}, each indexed by
  segment id. Potential counts every synapse whose presynaptic cell is active;
  connected counts only those with permanence >= connected-perm."
  [conn ^longs active-input ^double connected-perm]
  (let [n (long (:seg-count conn))
        pot (long-array n)
        con (long-array n)
        cp (f32 (double connected-perm))
        ^longs syn-seg (:syn-seg conn)
        ^longs syn-spn (:syn-pre-next conn)
        ^doubles syn-perm (:syn-perm conn)
        ^longs seg-cell (:seg-cell conn)
        syn-n (long (min (long (:syn-count conn))
                         (min (alength syn-seg)
                              (min (alength syn-spn) (alength syn-perm)))))
        seg-n (long (alength seg-cell))]
    (when (and (pos? n) (pos? (alength active-input)))
      (activity-kernel (:pre-head conn) syn-spn syn-seg seg-cell syn-perm
                       active-input pot con cp n syn-n seg-n))
    {:potential pot :connected con}))

(defn- indices-where-kernel [^longs arr ^long threshold ^long n]
  (native [^longs arr ^long threshold ^long n]
    (let [cnt (loop [i 0 c 0]
                (if (< i n)
                  (recur (+ i 1) (if (>= (aget arr i) threshold) (+ c 1) c))
                  c))
          out (long-array cnt)]
      (loop [i 0 j 0]
        (if (< i n)
          (if (>= (aget arr i) threshold)
            (do (aset out j i)
                (recur (+ i 1) (+ j 1)))
            (recur (+ i 1) j))
          out)))))

(defn indices-where
  "Sorted long-array of indices i where (>= (aget arr i) threshold)."
  ^longs [^longs arr ^long threshold]
  (let [n (alength arr)]
    (if (pos? n)
      (indices-where-kernel arr threshold n)
      (long-array 0))))

(defn map-segments-to-cells
  "Unique, sorted cells that own the given segments."
  ^longs [conn seg-ids]
  (let [^longs sc (:seg-cell conn)
        v (sort (distinct (keep (fn [id]
                                  (let [c (aget sc (long id))]
                                    (when (>= c 0) c)))
                                seg-ids)))
        out (long-array (count v))]
    (dotimes [i (count v)] (aset out i (long (nth v i))))
    out))

(defn filter-segments-by-cell
  "Sorted segment ids whose cell is in `cells`."
  ^longs [conn seg-ids cells]
  (let [^longs sc (:seg-cell conn)
        cell-set (set (map long cells))
        v (sort (filter (fn [id]
                          (let [c (aget sc (long id))]
                            (and (>= c 0) (contains? cell-set c))))
                        seg-ids))
        out (long-array (count v))]
    (dotimes [i (count v)] (aset out i (long (nth v i))))
    out))

(defn map-segments-to-synapse-counts
  "Synapse count for each segment id in `seg-ids`, as a map id -> count."
  [conn seg-ids]
  (let [^longs ssc (:seg-syn-count conn)]
    (into {} (map (fn [id] [(long id) (aget ssc (long id))])) seg-ids)))

(defn choose-best-segment-per-cell
  "For each cell in `cells`, choose its segment in `matching-segments` with
  the largest potential overlap; ties go to the first (lowest id)."
  ^longs [conn cells matching-segments ^longs overlaps]
  (let [^longs sc (:seg-cell conn)
        cell-set (set (map long cells))
        n (alength matching-segments)
        [res] (loop [i 0 m {}]
                (if (< i n)
                  (let [id (aget matching-segments i)
                        c (aget sc id)]
                    (if (and (>= c 0) (contains? cell-set c))
                      (let [cur (get m c)]
                        (recur (inc i)
                               (if (or (nil? cur) (> (aget overlaps id) (aget overlaps (long cur))))
                                 (assoc m c id) m)))
                      (recur (inc i) m)))
                  [m]))
        v (sort (vals res))
        out (long-array (count v))]
    (dotimes [i (count v)] (aset out i (long (nth v i))))
    out))

(defn choose-best-segment-per-column
  "For each column covered by `matching-cells`, choose the matching segment
  with the largest potential overlap; ties go to the lowest id."
  ^longs [conn matching-cells matching-segments ^longs overlaps ^long cells-per-column]
  (let [^longs sc (:seg-cell conn)
        cell-set (set (map long matching-cells))
        n (alength matching-segments)
        [res] (loop [i 0 m {}]
                (if (< i n)
                  (let [id (aget matching-segments i)
                        c (aget sc id)]
                    (if (and (>= c 0) (contains? cell-set c))
                      (let [col (quot (long c) cells-per-column)
                            cur (get m col)]
                        (recur (inc i)
                               (if (or (nil? cur)
                                       (> (aget overlaps id) (aget overlaps (long cur)))
                                       (and (= (aget overlaps id) (aget overlaps (long cur)))
                                            (< c (aget sc (long cur)))))
                                 (assoc m col id) m)))
                      (recur (inc i) m)))
                  [m]))
        v (sort (vals res))
        out (long-array (count v))]
    (dotimes [i (count v)] (aset out i (long (nth v i))))
    out))

(defn cells-with-fewest-segments
  "For each column in `columns`, pick one live cell with the fewest segments,
  breaking ties uniformly at random with rng."
  ^longs [conn rng columns ^long cells-per-column dead-cells]
  (let [^longs csc (:cell-seg-count conn)
        dead (set (map long dead-cells))
        cols (vec columns)
        out (loop [i 0 acc []]
              (if (< i (count cols))
                (let [col (long (nth cols i))
                      start (* col cells-per-column)
                      cells (filterv #(not (contains? dead %))
                                     (range start (+ start cells-per-column)))]
                  (if (seq cells)
                    (let [min-count (reduce (fn [^long m c]
                                              (let [n (aget csc (long c))]
                                                (if (< n m) n m)))
                                            9223372036854775807 cells)
                          tied (filterv #(= (aget csc (long %)) min-count) cells)]
                      (recur (inc i) (conj acc (nth tied (rng/next-int! rng (count tied))))))
                    (recur (inc i) acc)))
                acc))
        a (long-array (count out))]
    (dotimes [i (count out)] (aset a i (long (nth out i))))
    a))

;; --- learning updates -----------------------------------------------------------------------

(defn adjust-synapses
  "On each segment in `seg-ids`: active synapses (presynaptic cell in
  `active-input`) change by +inc, all other synapses by +dec (negative to
  depress). Permanences are clipped to [0, 1] and any synapse that reaches
  0.0 is destroyed (unlinked from its segment and posting list, and its slot
  can be reused). Mutates `conn` in place; only the returned value is valid
  afterwards."
  [conn ^longs seg-ids ^longs active-input ^double inc-amt ^double dec-amt]
  (let [stamp (mark-active! conn active-input)
        ^longs mask (:mask conn)
        ^longs sh (:seg-head conn)
        ^longs sp (:syn-pre conn)
        ^doubles sper (:syn-perm conn)
        ^longs sn (:syn-next conn)
        ^longs sseg (:syn-seg conn)
        ^longs spn (:syn-pre-next conn)
        ^longs phead (:pre-head conn)
        ^longs fh (:syn-free-head conn)
        ^longs ssc (:seg-syn-count conn)
        n (alength seg-ids)]
    (dotimes [k n]
      (let [id (aget seg-ids k)]
        (loop [e (aget sh id) head -1 cnt 0]
          (if (>= e 0)
            (let [next-e (aget sn e)
                  p (aget sper e)
                  p' (f32 (max 0.0 (min 1.0 (if (= (aget mask (aget sp e)) stamp)
                                              (+ p (f32 inc-amt))
                                              (+ p (f32 dec-amt))))))]
              (if (> p' 0.0)
                (do (aset sper e p')
                    (aset sn e head)
                    (recur next-e e (inc cnt)))
                (do (remove-synapse! phead sp spn sn sseg sper fh e)
                    (recur next-e head cnt))))
            (do (aset sh id head)
                (aset ssc id cnt)))))))
  conn)

(defn adjust-active-synapses
  "Like adjust-synapses, but only synapses whose presynaptic cell is active
  are changed (used to punish incorrect predictions). Synapses that reach
  0.0 are destroyed, as in adjust-synapses. Mutates `conn` in place; only the
  returned value is valid afterwards."
  [conn ^longs seg-ids ^longs active-input ^double delta]
  (let [stamp (mark-active! conn active-input)
        ^longs mask (:mask conn)
        ^longs sh (:seg-head conn)
        ^longs sp (:syn-pre conn)
        ^doubles sper (:syn-perm conn)
        ^longs sn (:syn-next conn)
        ^longs sseg (:syn-seg conn)
        ^longs spn (:syn-pre-next conn)
        ^longs phead (:pre-head conn)
        ^longs fh (:syn-free-head conn)
        ^longs ssc (:seg-syn-count conn)
        n (alength seg-ids)]
    (dotimes [k n]
      (let [id (aget seg-ids k)]
        (loop [e (aget sh id) head -1 cnt 0]
          (if (>= e 0)
            (let [next-e (aget sn e)
                  p (aget sper e)
                  p' (if (= (aget mask (aget sp e)) stamp)
                       (f32 (max 0.0 (min 1.0 (+ p (f32 delta)))))
                       p)]
              (if (> p' 0.0)
                (do (aset sper e p')
                    (aset sn e head)
                    (recur next-e e (inc cnt)))
                (do (remove-synapse! phead sp spn sn sseg sper fh e)
                    (recur next-e head cnt))))
            (do (aset sh id head)
                (aset ssc id cnt)))))))
  conn)

(defn- grow-one
  "Add up to max-new synapses on segment id to distinct growth candidates not
  already present, at initial-permanence. Reuses destroyed synapse slots when
  available. Mutates `conn` in place; returns [conn' added] and only the
  returned map is valid afterwards."
  [conn rng id growth-candidates ^long max-new ^double initial-perm]
  (if (not (pos? max-new))
    [conn 0]
    (let [id (long id)
          ^longs sc (:seg-cell conn)
          ^longs sh (:seg-head conn)
          ^longs sp0 (:syn-pre conn)
          ^longs sn0 (:syn-next conn)]
      (if (< (aget sc id) 0)
        [conn 0]
        (let [existing (loop [e (aget sh id) s #{}]
                         (if (>= e 0)
                           (recur (aget sn0 e) (conj s (aget sp0 e)))
                           s))
              avail (filterv (fn [pre] (not (contains? existing (long pre))))
                             (vec growth-candidates))
              pick (rng/sample-vector rng avail (min max-new (count avail)))]
          (if (empty? pick)
            [conn 0]
            (let [k (count pick)
                  start (long (:syn-count conn))
                  conn (ensure-syn-capacity conn (+ start k))
                  ^longs sp (:syn-pre conn)
                  ^doubles sper (:syn-perm conn)
                  ^longs sn (:syn-next conn)
                  ^longs sh (:seg-head conn)
                  ^longs ssc (:seg-syn-count conn)
                  ^longs sseg (:syn-seg conn)
                  ^longs spn (:syn-pre-next conn)
                  ^longs phead (:pre-head conn)
                  ^longs fh (:syn-free-head conn)
                  head0 (aget sh id)]
              (let [[next-new head]
                    (loop [i 0 next-new start head head0]
                      (if (< i k)
                        (let [fhv (aget fh 0)
                              e (if (>= fhv 0)
                                  (do (aset fh 0 (aget sn fhv)) fhv)
                                  next-new)
                              next-new (if (>= fhv 0) next-new (inc next-new))
                              pre (long (nth pick i))]
                          (aset sp e pre)
                          (aset sper e (f32 initial-perm))
                          (aset sn e head)
                          (aset sseg e id)
                          (aset spn e (aget phead pre))
                          (aset phead pre e)
                          (aset sh id e)
                          (aset ssc id (inc (aget ssc id)))
                          (recur (inc i) next-new e))
                        [next-new head]))]
                [(assoc conn :syn-count next-new) k]))))))))

(defn grow-synapses-to-sample
  "Grow synapses on each segment id in `seg-ids`. `max-news` is either a
  number (same for every segment) or a map segment-id -> max new synapses.
  Mutates arrays in `conn`; returns the updated connections, and only the
  returned value is valid afterwards."
  [conn rng ^longs seg-ids growth-candidates max-news ^double initial-perm]
  (let [n (alength seg-ids)]
    (loop [k 0 c conn]
      (if (< k n)
        (let [id (aget seg-ids k)
              mx (cond
                   (number? max-news) (long max-news)
                   (map? max-news) (long (get max-news id 0))
                   (fn? max-news) (long (max-news id))
                   :else (long 0))
              [c' _] (grow-one c rng id growth-candidates mx initial-perm)]
          (recur (inc k) c'))
        c))))

(defn create-and-grow-segments
  "Create one segment per cell in `cells` and grow up to `max-new` synapses
  on each from `growth-candidates`. Mutates arrays in `conn`; returns
  [conn' new-ids], and only the returned map is valid afterwards."
  [conn rng cells growth-candidates ^long max-new ^double initial-perm]
  (let [[conn ids] (create-segments conn cells)
        ^longs ids ids
        n (alength ids)]
    (loop [k 0 c conn]
      (if (< k n)
        (let [[c' _] (grow-one c rng (aget ids k) growth-candidates max-new initial-perm)]
          (recur (inc k) c'))
        [c ids]))))
