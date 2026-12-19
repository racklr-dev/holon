(ns holon.region.lifecycle
  "Deterministic placement geometry (dodeca resolution-3 cell mapping,
  centroid/dispersed/medoid, unique nearest-free addresses) and lifecycle
  helper formulas."
  (:require [holon.spatial :as spatial]))

(def placement-alpha 0.02)
(def placement-patience 20)
(def dispersed-norm 0.25)
(def dispersed-cos 0.50)
(def col-birth-window 20)
(def col-birth-min-obs 2)
(def col-death-patience 200)
(def min-region-cols 4)
(def region-enter 0.30)
(def birth-patience 50)
(def split-cut 0.15)
(def split-patience 100)
(def merge-link 0.35)
(def merge-patience 100)
(def region-death-patience 200)
(def cell-resolution 3)

(defn unsigned-compare [a b]
  (let [na (neg? (long a)) nb (neg? (long b))]
    (cond
      (and na (not nb)) 1
      (and (not na) nb) -1
      :else (compare (long a) (long b)))))

(defn normalize3 [[x y z]]
  (let [x (double x) y (double y) z (double z)
        n (Math/sqrt (+ (* x x) (* y y) (* z z)))]
    (if (> n 1e-12)
      [(/ x n) (/ y n) (/ z n)]
      [1.0 0.0 0.0])))

(def ^:private raw-cell-cache-limit 8192)
(def ^:private raw-cell-cache (atom {}))
(defn raw-cell
  "Map unit 3-vector to dodeca resolution-3 cell via lon/lat formula. Pure
  mapping memoized in a bounded cache; metadata never participates in state."
  [u]
  (if-let [[_ v] (find @raw-cell-cache u)]
    (long v)
    (let [[x y z] (normalize3 u)
          lon (* (/ 180.0 Math/PI) (Math/atan2 y x))
          lat (* (/ 180.0 Math/PI) (Math/asin (max -1.0 (min 1.0 z))))
          cell (long (spatial/lon-lat->cell [lon lat] (long cell-resolution)))]
      (swap! raw-cell-cache
             (fn [m]
               (if (>= (count m) raw-cell-cache-limit)
                 {u cell}
                 (assoc m u cell))))
      cell)))

(defn cell-neighbors-vector [cell]
  (vec (spatial/cell-neighbors (long cell))))

(defn nearest-free-cell
  "Nearest free cell to raw by hop distance; tie lowest unsigned cell ID."
  [raw occupied]
  (let [raw (long raw) occ (set (map long occupied))]
    (if-not (contains? occ raw)
      raw
      (loop [frontier [raw] visited #{raw}]
        (let [free (sort unsigned-compare (remove #(contains? occ %) frontier))]
          (if (seq free)
            (long (first free))
            (let [next (vec (distinct (for [c frontier
                                            nb (cell-neighbors-vector c)
                                            :when (not (contains? visited nb))]
                                        (long nb))))
                  visited (into visited next)]
              (if (empty? next)
                raw
                (recur next visited)))))))))

(defn placement-candidate-info
  "Compute raw placement cell for a region from member columns and report
  whether the centroid was dispersed (medoid path)."
  [members columns affinities]
  (let [members (vec members)
        n (count members)
        cols (mapv #(get columns %) members)
        ws (mapv #(max 0.0 (double (:visit-weight % 1.0))) cols)
        us (mapv #(normalize3 (:position % [1.0 0.0 0.0])) cols)
        [s0 s1 s2 sumw]
        (loop [i 0 s0 0.0 s1 0.0 s2 0.0 sumw 0.0]
          (if (< i n)
            (let [u (nth us i)
                  w (double (nth ws i))
                  u0 (double (nth u 0))
                  u1 (double (nth u 1))
                  u2 (double (nth u 2))]
              (recur (inc i)
                     (+ s0 (* w u0))
                     (+ s1 (* w u1))
                     (+ s2 (* w u2))
                     (+ sumw w)))
            [s0 s1 s2 sumw]))
        norm (Math/sqrt (+ 0.0 (* s0 s0) (* s1 s1) (* s2 s2)))
        c (if (> norm 1e-12)
            [(/ (double s0) norm) (/ (double s1) norm) (/ (double s2) norm)]
            [0.0 0.0 0.0])
        c0 (double (nth c 0)) c1 (double (nth c 1)) c2 (double (nth c 2))
        mean-cos (if (and (pos? norm) (pos? sumw))
                   (/ (loop [i 0 acc 0.0]
                        (if (< i n)
                          (let [u (nth us i)
                                w (double (nth ws i))
                                u0 (double (nth u 0))
                                u1 (double (nth u 1))
                                u2 (double (nth u 2))
                                dot (+ 0.0 (* u0 c0) (* u1 c1) (* u2 c2))]
                            (recur (inc i) (+ acc (* w dot))))
                          acc))
                      sumw)
                   0.0)
        dispersed? (or (< norm dispersed-norm) (< mean-cos dispersed-cos))]
    (if-not dispersed?
      {:candidate (raw-cell c) :dispersed? false}
      ;; medoid: largest sum of affinity to other members; tie lowest unsigned
      ;; cell ID then column ID
      (let [fn? (fn? affinities)
            aff-of (if fn?
                     (fn [a b] (double (affinities a b)))
                     (fn [a b]
                       (if-let [e (get affinities [a b])]
                         (double (if (map? e) (get e :a 0.0) e))
                         (if-let [e (get affinities [b a])]
                           (double (if (map? e) (get e :a 0.0) e))
                           0.0))))
            scored (loop [mi 0 out (transient [])]
                     (if (< mi n)
                       (let [m (nth members mi)
                             c (get columns m)
                             cell (raw-cell (:position c [1.0 0.0 0.0]))
                             score (loop [oi 0 acc 0.0]
                                     (if (< oi n)
                                       (let [o (nth members oi)]
                                         (recur (inc oi)
                                                (if (not= o m)
                                                  (+ acc (aff-of m o))
                                                  acc)))
                                       acc))]
                         (recur (inc mi)
                                (conj! out {:id m :score score :cell (long cell)})))
                       (persistent! out)))
            [best] (sort (fn [a b]
                           (let [c (compare (:score b) (:score a))]
                             (if (zero? c)
                               (let [cu (unsigned-compare (:cell a) (:cell b))]
                                 (if (zero? cu) (compare (pr-str (:id a)) (pr-str (:id b))) cu))
                               c)))
                         scored)]
        {:candidate (:cell best) :dispersed? true}))))
(defn placement-candidate
  "Compute raw placement cell for a region from member columns.
  columns map id->column map with :position and :visit-weight;
  affinities optional map pair->effective affinity (or fn [a b]->a)."
  [members columns affinities]
  (:candidate (placement-candidate-info members columns affinities)))

(defn update-placement-state
  "Return updated placement map and update record for one region after computing
  candidate. Does not resolve collisions: commit phase handles ordering."
  [placement candidate]
  (let [valid? (:placement-valid? placement false)
        raw-old (:placement-raw-cell placement)
        cand-old (:placement-candidate-cell placement)
        counter (long (:placement-stable-counter placement 0))]
    (cond
      (not valid?)
      (let [p (assoc placement
                     :placement-valid? true
                     :placement-raw-cell candidate
                     :placement-candidate-cell candidate
                     :placement-stable-counter 0
                     :placement-pending? true)]
        [p :immediate])
      (and (= candidate raw-old) (= candidate (:placement-cell placement)))
      [(assoc placement :placement-candidate-cell nil :placement-stable-counter 0
              :placement-pending? false) :unchanged]
      (= candidate raw-old)
      [(assoc placement :placement-candidate-cell nil :placement-stable-counter 0
              :placement-pending? false) :unchanged]
      (= candidate cand-old)
      (let [c (inc counter)]
        (if (>= c (long placement-patience))
          [(assoc placement :placement-candidate-cell candidate
                  :placement-stable-counter c
                  :placement-raw-cell candidate
                  :placement-pending? true) :commit]
          [(assoc placement :placement-candidate-cell candidate
                  :placement-stable-counter c :placement-pending? false) :pending]))
      :else
      [(assoc placement :placement-candidate-cell candidate
              :placement-stable-counter 1
              :placement-pending? false) :pending])))

(defn apply-placement-address
  "Finalize committed placement with unique cell assigned."
  [placement raw-cell assigned-cell displaced?]
  (assoc placement
         :placement-valid? true
         :placement-raw-cell (long raw-cell)
         :placement-cell (long assigned-cell)
         :placement-candidate-cell (long raw-cell)
         :placement-stable-counter 0
         :placement-pending? false
         :placement-displaced? (boolean displaced?)))

(defn alpha-decay-weight [alpha w active?]
  (+ (* (- 1.0 (double alpha)) (double w))
     (* (double alpha) (if active? 1.0 0.0))))
