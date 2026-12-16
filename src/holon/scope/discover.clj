(ns holon.scope.discover
  "Online scope discovery over sparse distributed codes.

  A symbol/context SDR arrives; a clusterer computes the mean centroid mass
  on its active bits (a soft overlap), assigns it to the best cluster above
  the level's threshold, or allocates a new cluster when the input is novel
  (allocate on surprise; nothing is overwritten). The assigned cluster's
  centroid is updated by exponential smoothing.

  `make-scope` pairs a fine level (high threshold: variants separate) with a
  coarse level (low threshold: similar variants merge), giving an online
  two-level scope path [coarse fine] without a batch clustering pass."
)

(set! *unchecked-math* true)

(defn- make-level [^long n ^double threshold ^double alpha]
  {:n n :threshold threshold :alpha alpha :centroids []})

(defn make-scope
  "A two-level online scope discoverer. Options: :n SDR width (bits),
  :fine-threshold (default 0.7), :coarse-threshold (default 0.25),
  :alpha centroid smoothing (default 0.1)."
  [{:keys [n fine-threshold coarse-threshold alpha]
    :or {n 128 fine-threshold 0.7 coarse-threshold 0.25 alpha 0.1}}]
  {:n (long n)
   :fine (make-level n (double fine-threshold) (double alpha))
   :coarse (make-level n (double coarse-threshold) (double alpha))
   :observations 0})

(defn- similarity ^double [^doubles centroid ^longs bits]
  (let [w (alength bits)
        n (alength centroid)]
    (if (zero? w)
      0.0
      (/ (loop [i 0 s 0.0]
           (if (< i w)
             (let [b (aget bits i)]
               (recur (inc i) (+ s (if (and (>= b 0) (< b n)) (aget centroid b) 0.0))))
             s))
         (double w)))))

(defn- update-centroid! [^doubles c ^longs bits ^double alpha ^long n]
  (let [w (alength bits)]
    (dotimes [i n] (aset c i (* (- 1.0 alpha) (aget c i))))
    (dotimes [i w]
      (let [b (aget bits i)]
        (when (and (>= b 0) (< b n))
          (aset c b (+ (aget c b) alpha)))))
    c))

(defn- observe-level
  "Assign one SDR to a level. Returns [level' {:id :similarity :created?}]."
  [{:keys [^long n :threshold :alpha :centroids] :as level} ^longs bits]
  (let [thr (double threshold)
        alpha (double alpha)
        nc (count centroids)
        [best-id best-sim]
        (loop [i 0 bi -1 bs -1.0]
          (if (< i nc)
            (let [s (similarity (nth centroids i) bits)]
              (if (> s bs) (recur (inc i) i s) (recur (inc i) bi bs)))
            [bi bs]))]
    (if (and (>= best-id 0) (>= best-sim thr))
      (do
        (update-centroid! (nth centroids best-id) bits alpha n)
        [level {:id best-id :similarity best-sim :created? false}])
      (let [c (double-array n)]
        (dotimes [i (alength bits)]
          (let [b (aget bits i)]
            (when (and (>= b 0) (< b n)) (aset c b 1.0))))
        [(update level :centroids conj c)
         {:id nc :similarity (if (neg? best-sim) 0.0 best-sim) :created? true}]))))

(defn observe!
  "Observe one SDR (sorted long-array of active bits). Returns [scope' result]
  where result is {:path [coarse-id fine-id] :created [coarse? fine?]
  :fine-similarity :coarse-similarity}."
  [{:keys [fine coarse] :as scope} bits]
  (let [^longs bits (if (instance? (Class/forName "[J") bits) bits (long-array (map long bits)))
        [fine' fres] (observe-level fine bits)
        [coarse' cres] (observe-level coarse bits)]
    [(assoc scope
            :fine fine'
            :coarse coarse'
            :observations (inc (long (:observations scope))))
     {:path [(:id cres) (:id fres)]
      :created [(:created? cres) (:created? fres)]
      :fine-similarity (:similarity fres)
      :coarse-similarity (:similarity cres)}]))

(defn fine-count [scope] (count (:centroids (:fine scope))))
(defn coarse-count [scope] (count (:centroids (:coarse scope))))
