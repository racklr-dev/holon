(ns bnm-ab.world
  "Deterministic planted hierarchical multi-channel synthetic world for the
  bnm/holon Stage 1a A/B. 14 nodes (8 leaves, 4 mids, 2 regions), 6 channels;
  Poisson weekly counts driven by planted lag-1 parent->child, sibling lateral
  and self excitation links (rate_t = base + sum_l weight_l * count_source(t-1)),
  plus decoy neighbour candidates in the structure. Node ids start with r/ so
  bnm.geo/kind classifies all as :region and bnm's :bottom-up #{:country}
  default does not special-case the synthetic parents."
  (:require [augur.math :as m]))

(def C 6)

(def regions ["r/reg0" "r/reg1"])
(def mids ["r/mid0" "r/mid1" "r/mid2" "r/mid3"])
(def leaves (mapv #(str "r/leaf" %) (range 8)))
(def all-ids (vec (concat leaves mids regions)))

(def level-of
  (merge (into {} (map #(vector % 0) leaves))
         (into {} (map #(vector % 1) mids))
         (into {} (map #(vector % 2) regions))))

(def parent-map
  {"r/leaf0" ["r/mid0"] "r/leaf1" ["r/mid0"]
   "r/leaf2" ["r/mid1"] "r/leaf3" ["r/mid1"]
   "r/leaf4" ["r/mid2"] "r/leaf5" ["r/mid2"]
   "r/leaf6" ["r/mid3"] "r/leaf7" ["r/mid3"]
   "r/mid0" ["r/reg0"] "r/mid1" ["r/reg0"]
   "r/mid2" ["r/reg1"] "r/mid3" ["r/reg1"]
   "r/reg0" [] "r/reg1" []})

(def child-map
  (reduce (fn [acc [c ps]]
            (reduce (fn [a p] (update a p (fnil conj []) c)) acc ps))
          (into {} (map #(vector % []) all-ids))
          parent-map))

(def neighbor-pairs
  ;; true sibling pairs (one direction planted true, reverse is a decoy) plus
  ;; explicit decoy candidate pairs across branches/levels.
  [["r/leaf0" "r/leaf1"] ["r/leaf2" "r/leaf3"]
   ["r/leaf4" "r/leaf5"] ["r/leaf6" "r/leaf7"]
   ["r/mid0" "r/mid1"] ["r/mid2" "r/mid3"]
   ["r/leaf0" "r/leaf2"] ["r/leaf1" "r/leaf3"]
   ["r/leaf4" "r/leaf6"] ["r/leaf5" "r/leaf7"]
   ["r/leaf0" "r/leaf5"] ["r/leaf2" "r/leaf7"]
   ["r/mid0" "r/mid2"] ["r/mid1" "r/mid3"]
   ["r/reg0" "r/reg1"]])

(defn- neighbor-map []
  (reduce (fn [acc [a b]]
            (-> acc (update a (fnil conj []) b) (update b (fnil conj []) a)))
          {} neighbor-pairs))

(defn true-links
  "Planted directed links (excluding self) with channel/weight specs. All
  source->target pairs are candidates in the full structure."
  []
  (vec
   (concat
    ;; parent -> child, 12 links
    (for [[src target tc sc] [["r/mid0" "r/leaf0" 0 0]
                              ["r/mid0" "r/leaf1" 1 1]
                              ["r/mid1" "r/leaf2" 2 2]
                              ["r/mid1" "r/leaf3" 3 3]
                              ["r/mid2" "r/leaf4" 4 4]
                              ["r/mid2" "r/leaf5" 5 5]
                              ["r/mid3" "r/leaf6" 0 0]
                              ["r/mid3" "r/leaf7" 1 1]
                              ["r/reg0" "r/mid0" 2 0]
                              ["r/reg0" "r/mid1" 3 1]
                              ["r/reg1" "r/mid2" 4 2]
                              ["r/reg1" "r/mid3" 5 3]]]
      {:src src :target target :tc tc :sc sc :weight 0.7 :kind :parent})
    ;; sibling lateral links, 5 links
    (for [[src target tc sc] [["r/leaf0" "r/leaf1" 2 0]
                              ["r/leaf3" "r/leaf2" 4 1]
                              ["r/leaf4" "r/leaf5" 0 2]
                              ["r/leaf7" "r/leaf6" 3 1]
                              ["r/mid0" "r/mid1" 0 2]]]
      {:src src :target target :tc tc :sc sc :weight 0.5 :kind :neighbor}))))

(defn self-links
  "Self excitation on every node's channel 0."
  []
  (mapv (fn [id] {:src id :target id :tc 0 :sc 0 :weight 0.2 :kind :self}) all-ids))

(defn make-structure
  "Full candidate structure; nodes bottom-up. :neighbors lists candidate
  source neighbours symmetrically."
  []
  (let [nm (neighbor-map)]
    {:nodes (vec (for [id all-ids]
                   {:id id
                    :level (level-of id)
                    :parents (vec (sort (get parent-map id)))
                    :neighbors (vec (sort (get nm id)))
                    :children (vec (sort (get child-map id)))}))}))

(defn clean-structure
  "Full structure with decoy neighbour candidates removed: each node keeps
  only neighbour sources whose directed source->target link is planted."
  []
  (let [true-set (set (map (juxt :src :target) (true-links)))
        s (make-structure)]
    (assoc s :nodes
           (mapv (fn [n]
                   (assoc n :neighbors
                          (vec (filter #(contains? true-set [% (:id n)])
                                       (:neighbors n)))))
                 (:nodes s)))))

(defn flat-structure
  "Full structure with parent/child hierarchy removed (neighbour candidates
  kept)."
  []
  (let [s (make-structure)]
    (assoc s :nodes (mapv #(assoc % :parents [] :children []) (:nodes s)))))

(defn candidate-links
  "All candidate cross-node directed links src->target present in structure
  (parents + neighbours), each with :true? from the planted cross-node set."
  [structure]
  (let [true-set (set (map (juxt :src :target) (true-links)))]
    (vec (for [n (:nodes structure)
               src (distinct (concat (:parents n) (:neighbors n)))
               :when (not= src (:id n))]
           {:src src :target (:id n) :label (contains? true-set [src (:id n)])
            :struct-kind (if (some #{src} (:parents n)) :parent :neighbor)}))))

(def channel-base [2.0 1.5 1.7 1.2 1.4 1.1])
(def node-scale (merge (into {} (map #(vector % 0.9) leaves))
                       (into {} (map #(vector % 1.0) mids))
                       (into {} (map #(vector % 1.1) regions))))

(defn generate-observations
  "Generate `bins` bins of raw Poisson counts from the planted network.
  Optional base-rate changepoint from :shift-bin on :shift-node :shift-channel
  multiplying its baseline by :shift-factor. Returns {:bins [...] :meta {...}};
  each bin maps node-id -> double-array 6."
  [& {:keys [seed bins shift-bin shift-node shift-channel shift-factor]
      :or {seed 12345 bins 700 shift-factor 3.0}}]
  (let [g (m/rng seed)
        n (count all-ids)
        idx (zipmap all-ids (range))
        nch (* n C)
        hist (double-array nch)
        links (concat (true-links) (self-links))
        by-target (group-by :target links)
        _ (assert (every? #(contains? idx (:src %)) links))
        out (transient [])
        post-mean (volatile! nil)
        post-sum (volatile! 0.0)
        post-n (volatile! 0)
        result
        (loop [t 0 out out]
          (if (< t bins)
            (let [rates (double-array nch)]
              (doseq [i (range n)]
                (let [id (nth all-ids i)
                      scale (node-scale id)
                      lks (get by-target id [])]
                  (dotimes [c C]
                    (let [base (* scale (nth channel-base c))
                          base (if (and shift-bin (>= t shift-bin)
                                        (= id shift-node) (= c shift-channel))
                                 (* shift-factor base) base)
                          exc (loop [ls lks acc 0.0]
                                (if (seq ls)
                                  (let [lk (first ls)]
                                    (recur (rest ls)
                                           (if (= (long (:tc lk)) c)
                                             (let [sidx (idx (:src lk))
                                                   h (aget hist (+ (* sidx C) (:sc lk)))]
                                               (+ acc (* (:weight lk) h)))
                                             acc)))
                                  acc))
                          rate (Math/max 0.001 (+ base exc))]
                      (aset rates (+ (* i C) c) rate)))))
              (when (and shift-bin (>= t shift-bin) shift-node shift-channel)
                (let [i (idx shift-node)]
                  (vreset! post-sum (+ (double @post-sum)
                                       (aget rates (+ (* i C) shift-channel))))
                  (vreset! post-n (inc (long @post-n)))
                  (vreset! post-mean (/ (double @post-sum) (double @post-n)))))
              ;; draw and record
              (let [b (reduce (fn [m i]
                                (let [id (nth all-ids i)
                                      arr (double-array C)]
                                  (dotimes [c C]
                                    (aset arr c (double (m/poisson! g (aget rates (+ (* i C) c))))))
                                  (assoc m id arr)))
                              {} (range n))]
                ;; histories updated from bin arrays
                (doseq [i (range n)
                        :let [id (nth all-ids i)
                              ^doubles arr (get b id)]]
                  (dotimes [c C]
                    (aset hist (+ (* i C) c) (aget arr c))))
                (recur (inc t) (conj! out b))))
            (persistent! out)))]
    {:bins result
     :meta {:seed seed :bins bins :shift-bin shift-bin
            :shift-node shift-node :shift-channel shift-channel
            :shift-factor shift-factor
            :post-shift-true-mean (when (and shift-bin @post-n (pos? (long @post-n)))
                                    (/ (double @post-sum) (double @post-n)))}}))

(defn structure-summary [structure]
  (let [cl (candidate-links structure)
        trues (filter :label cl)
        decs (remove :label cl)]
    {:nodes (count (:nodes structure))
     :candidate-links (count cl)
     :true-links (count trues)
     :decoy-links (count decs)}))
