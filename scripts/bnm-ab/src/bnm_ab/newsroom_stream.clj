(ns bnm-ab.newsroom-stream
  "Deterministic seeded two-source newsroom-like synthetic event stream.

  Fixed pre-registered parameters (see scripts/bnm-ab/challenge.md):
  seed 20261218, 364 weekly bins, 13-node fixed structure (1 world, 2 regions,
  4 countries, 6 local actors), 6 event channels, two sources gdelt/icews
  (independent Poisson halves summed for the observation tensor), Poisson
  base rates with slow sinusoidal drift plus four scheduled escalation shifts.
  No external repository is read or modified."
  (:require [augur.math :as m]))

(def C 6)
(def seed 20261218)
(def n-bins 364)
(def burn-in-bins 169)
(def period-bins 13)
(def eval-period-start 13) ; period 13 starts at bin 169
(def channels [:verbal-coop :material-coop :verbal-conflict
               :protest :coercion :violence])
(def source-names ["gdelt" "icews"])

(def structure
  {:nodes
   [{:id "world" :kind :world :level 5
     :parents [] :neighbors [] :children ["r/0" "r/1"]}
    {:id "r/0" :kind :region :level 4
     :parents ["world"] :neighbors ["r/1"] :children ["c/0" "c/1"]}
    {:id "r/1" :kind :region :level 4
     :parents ["world"] :neighbors ["r/0"] :children ["c/2" "c/3"]}
    {:id "c/0" :kind :country :level 2
     :parents ["r/0"] :neighbors ["c/1" "c/2"] :children ["a/0" "a/1"]}
    {:id "c/1" :kind :country :level 2
     :parents ["r/0"] :neighbors ["c/0"] :children ["a/2"]}
    {:id "c/2" :kind :country :level 2
     :parents ["r/1"] :neighbors ["c/3" "c/0"] :children ["a/3" "a/4"]}
    {:id "c/3" :kind :country :level 2
     :parents ["r/1"] :neighbors ["c/2"] :children ["a/5"]}
    {:id "a/0" :kind :actor :level 1
     :parents ["c/0"] :neighbors ["a/1"] :children []}
    {:id "a/1" :kind :actor :level 1
     :parents ["c/0"] :neighbors ["a/0"] :children []}
    {:id "a/2" :kind :actor :level 1
     :parents ["c/1"] :neighbors ["a/3"] :children []}
    {:id "a/3" :kind :actor :level 1
     :parents ["c/2"] :neighbors ["a/2"] :children []}
    {:id "a/4" :kind :actor :level 1
     :parents ["c/2"] :neighbors ["a/5"] :children []}
    {:id "a/5" :kind :actor :level 1
     :parents ["c/3"] :neighbors ["a/4"] :children []}]})

(def base-rates
  "Per-kind, per-channel base weekly counts."
  {:world [20.0 10.0 15.0 8.0 5.0 10.0]
   :region [10.0 5.0 8.0 4.0 2.5 5.0]
   :country [5.0 2.5 4.0 2.0 1.2 2.5]
   :actor [2.0 1.0 1.5 0.8 0.5 1.0]})

(def scheduled-escalations
  "Fixed multiplicative rate shifts active on [from-bin, to-bin)."
  [{:node "c/1" :channel 5 :from 195 :to 247 :factor 3.0}
   {:node "a/2" :channel 3 :from 247 :to 299 :factor 3.2}
   {:node "c/2" :channel 1 :from 260 :to 312 :factor 2.5}
   {:node "a/4" :channel 2 :from 299 :to 338 :factor 2.4}])

(def node-phases
  {"world" 0 "r/0" 1 "r/1" 2 "c/0" 3 "c/1" 4 "c/2" 5 "c/3" 6
   "a/0" 0 "a/1" 1 "a/2" 2 "a/3" 3 "a/4" 4 "a/5" 5})

(defn drift-factor [node-id t]
  (+ 1.0 (* 0.15 (Math/sin (+ (/ (* 2.0 Math/PI (double t)) 90.0)
                               (* 0.7 (double (get node-phases node-id 0))))))))

(defn node-rates [node t]
  (let [id (:id node)
        kind (:kind node)
        base (get base-rates kind (:actor base-rates))]
    (double-array
     (for [c (range C)]
       (let [shift (reduce (fn [f {:keys [node channel from to factor]}]
                             (if (and (= node id) (= channel c)
                                      (>= t from) (< t to))
                               (* f factor)
                               f))
                           1.0 scheduled-escalations)]
         (Math/max 0.001 (* (double (nth base c))
                            (drift-factor id t) shift)))))))

(defn generate
  "Generate the fixed newsroom-like stream. Returns structure, summed bins and
  per-source bins (maps node-id -> double-array 6)."
  []
  (let [nodes (:nodes structure)
        ids (mapv :id nodes)
        s-g (m/rng (+ seed 101))
        s-i (m/rng (+ seed 202))
        draw-bin (fn [rng t]
                   (into {}
                         (for [node nodes
                               :let [rates (node-rates node t)
                                     id (:id node)
                                     arr (double-array C)
                                     _ (dotimes [c C]
                                         (aset arr c (double (m/poisson! rng (aget rates c)))))]]
                           [id arr])))
        gbins (vec (for [t (range n-bins)] (draw-bin s-g t)))
        ibins (vec (for [t (range n-bins)] (draw-bin s-i t)))
        bins (mapv (fn [gb ib]
                     (into {}
                           (for [id ids
                                 :let [a (double-array C)
                                       ^doubles ga (get gb id)
                                       ^doubles ia (get ib id)]]
                             (do (dotimes [c C]
                                   (aset a c (+ (aget ga c) (aget ia c))))
                                 [id a]))))
                   gbins ibins)]
    {:structure structure
     :bins bins
     :bins-by-source {"gdelt" gbins "icews" ibins}
     :meta {:seed seed :bins n-bins :burn-in-bins burn-in-bins
            :period-bins period-bins :eval-period-start eval-period-start
            :channels channels :source-names source-names
            :node-count (count ids) :nodes ids
            :scheduled-escalations scheduled-escalations}}))

(defn write-canonical!
  "Write the deterministic canonical TSV digest for hash verification:
  header line then rows `bin source node channel count` in fixed order
  (bins 0..n-1, sources gdelt then icews, nodes in structure order,
  channels 0..5). Counts are integer doubles printed as integers."
  [g path]
  (clojure.java.io/make-parents path)
  (with-open [w (clojure.java.io/writer path)]
    (.write w (str "# newsroom-like stream seed=" seed " bins=" n-bins
                   " period-bins=" period-bins " eval-period-start="
                   eval-period-start " channels=" (count channels) "\n"))
    (.write w "bin\tsource\tnode\tchannel\tcount\n")
    (doseq [t (range n-bins)
            src source-names
            node (:nodes structure)
            :let [id (:id node)
                  ^doubles arr (get-in g [:bins-by-source src t id])]
            c (range C)]
      (let [v (aget arr c)]
        (.write w (str t "\t" src "\t" id "\t" c "\t" (long v) "\n")))))
  path)

(defn period-totals
  "Sum bins into non-overlapping `period-bins` periods; returns vector of maps
  node-id -> double-array 6 (only complete periods)."
  [bins]
  (let [p (long period-bins)
        n (quot (count bins) p)
        ids (mapv :id (:nodes structure))]
    (vec (for [k (range n)]
           (into {}
                 (for [id ids
                       :let [arr (double-array C)]]
                   (do
                     (dotimes [c C]
                       (aset arr c
                             (loop [j 0 s 0.0]
                               (if (< j p)
                                 (recur (inc j)
                                        (+ s (aget ^doubles
                                                   (get (nth bins (+ (* k p) j)) id)
                                                   c)))
                                 s))))
                     [id arr])))))))
