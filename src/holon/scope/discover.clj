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

(defn- make-level [^long n ^double threshold ^double alpha max-centroids]
  {:n n :threshold threshold :alpha alpha :max max-centroids :centroids [] :capped 0})

(defn make-scope
  "A two-level online scope discoverer. Options: :n SDR width (bits),
  :fine-threshold (default 0.7), :coarse-threshold (default 0.25),
  :alpha centroid smoothing (default 0.1), :max-fine / :max-coarse
  maximum centroid counts (defaults 2048 / 256). When full, a novel SDR
  folds into the nearest existing centroid instead of growing without bound."
  [{:keys [n fine-threshold coarse-threshold alpha max-fine max-coarse]
    :or {n 128 fine-threshold 0.7 coarse-threshold 0.25 alpha 0.1
         max-fine 2048 max-coarse 256}}]
  {:n (long n)
   :fine (make-level n (double fine-threshold) (double alpha) (long max-fine))
   :coarse (make-level n (double coarse-threshold) (double alpha) (long max-coarse))
   :fine-parents {}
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
  [{:keys [^long n :threshold :alpha :centroids :max] :as level} ^longs bits]
  (let [thr (double threshold)
        alpha (double alpha)
        nc (count centroids)
        [best-id best-sim]
        (loop [i 0 bi -1 bs -1.0]
          (if (< i nc)
            (let [s (similarity (nth centroids i) bits)]
              (if (>= s bs) (recur (inc i) i s) (recur (inc i) bi bs)))
            [bi bs]))
        max-n (when max (long max))]
    (cond
      (and (>= best-id 0) (>= best-sim thr))
      (do
        (update-centroid! (nth centroids best-id) bits alpha n)
        [level {:id best-id :similarity best-sim :created? false}])

      (and max-n (>= nc max-n) (>= best-id 0))
      (do
        (update-centroid! (nth centroids best-id) bits alpha n)
        [(update level :capped inc)
         {:id best-id :similarity (if (neg? best-sim) 0.0 best-sim)
          :created? false :capped? true}])

      :else
      (let [c (double-array n)]
        (dotimes [i (alength bits)]
          (let [b (aget bits i)]
            (when (and (>= b 0) (< b n)) (aset c b 1.0))))
        [(update level :centroids conj c)
         {:id nc :similarity (if (neg? best-sim) 0.0 best-sim) :created? true}]))))

(defn- force-level
  "Allocate a new centroid for `bits` regardless of threshold (unless at
  capacity, in which case fold into the nearest). Used on persistent surprise
  growth."
  [{:keys [^long n :alpha :centroids :max] :as level} ^longs bits]
  (let [alpha (double alpha)
        nc (count centroids)
        [best-id best-sim]
        (loop [i 0 bi -1 bs -1.0]
          (if (< i nc)
            (let [s (similarity (nth centroids i) bits)]
              (if (>= s bs) (recur (inc i) i s) (recur (inc i) bi bs)))
            [bi bs]))
        max-n (when max (long max))]
    (cond
      (and max-n (>= nc max-n) (>= best-id 0))
      (do
        (update-centroid! (nth centroids best-id) bits alpha n)
        [(update level :capped inc) {:id best-id :similarity (if (neg? best-sim) 0.0 best-sim)
                                      :created? false :capped? true}])
      :else
      (let [c (double-array n)]
        (dotimes [i (alength bits)]
          (let [b (aget bits i)]
            (when (and (>= b 0) (< b n)) (aset c b 1.0))))
        [(update level :centroids conj c)
         {:id nc :similarity (if (neg? best-sim) 0.0 best-sim) :created? true :capped? false}]))))

(defn force-observe!
  "Like observe!, but allocates fresh fine and coarse centroids on surprise
  growth even if the SDR is above the similarity threshold. Returns
  [scope' result] with the same shape as observe!."
  [{:keys [fine coarse] :as scope} bits]
  (let [^longs bits (if (instance? (Class/forName "[J") bits) bits (long-array (map long bits)))
        [fine' fres] (force-level fine bits)
        [coarse' cres] (force-level coarse bits)
        c-id (:id cres) f-id (:id fres)]
    [(-> scope
         (assoc :fine fine' :coarse coarse')
         (update :observations inc)
         (update-in [:fine-parents f-id] (fnil conj #{}) c-id))
     {:path [c-id f-id]
      :created [(boolean (:created? cres)) (boolean (:created? fres))]
      :capped [(boolean (:capped? cres)) (boolean (:capped? fres))]
      :fine-similarity (:similarity fres)
      :coarse-similarity (:similarity cres)
      :forced? true}]))

(defn observe!
  "Observe one SDR (sorted long-array of active bits). Returns [scope' result]
  where result is {:path [coarse-id fine-id] :created [coarse? fine?]
  :fine-similarity :coarse-similarity}."
  [{:keys [fine coarse] :as scope} bits]
  (let [^longs bits (if (instance? (Class/forName "[J") bits) bits (long-array (map long bits)))
        [fine' fres] (observe-level fine bits)
        [coarse' cres] (observe-level coarse bits)]
    (let [c-id (:id cres) f-id (:id fres)]
      [(-> scope
           (assoc :fine fine' :coarse coarse')
           (update :observations inc)
           (update-in [:fine-parents f-id] (fnil conj #{}) c-id))
       {:path [c-id f-id]
        :created [(boolean (:created? cres)) (boolean (:created? fres))]
        :capped [(boolean (:capped? cres)) (boolean (:capped? fres))]
        :fine-similarity (:similarity fres)
        :coarse-similarity (:similarity cres)}])))

(defn fine-count [scope] (count (:centroids (:fine scope))))
(defn coarse-count [scope] (count (:centroids (:coarse scope))))

(defn scope->structure
  "Turn a discovered two-level scope into a lattice structure: one coarse
  parent node (level 1) per coarse cluster with its fine clusters as
  :children, and one fine node (level 0) per fine cluster with the coarse
  cluster(s) it was observed under as :parents. Node ids are
  \"scope/c<id>\" and \"scope/f<id>\". Returns {:nodes [...]}."
  [scope]
  (let [nc (coarse-count scope)
        nf (fine-count scope)
        fp (:fine-parents scope)
        coarse-children (reduce (fn [m [f ps]]
                                  (reduce (fn [m p]
                                            (update m p (fnil conj []) (str "scope/f" f)))
                                          m ps))
                                {} fp)
        coarse-nodes (mapv (fn [c]
                             {:id (str "scope/c" c) :level 1
                              :children (vec (sort (get coarse-children c [])))})
                           (range nc))
        fine-nodes (mapv (fn [f]
                           {:id (str "scope/f" f) :level 0
                            :parents (mapv #(str "scope/c" %) (sort (get fp f #{})))})
                         (range nf))]
    {:nodes (into coarse-nodes fine-nodes)}))
