(ns holon.columns.column-pooler-test
  "Cases ported from htmresearch's column_pooler_unit_test.py and
  column_pooler_test.py, followed by the recall targets of issue #55."
  (:require [clojure.set :as set]
            [clojure.test :refer [deftest is testing]]
            [holon.arrays :as arrays]
            [holon.columns.column-pooler :as cp]
            [holon.rng :as rng]))

(def ^:private width (* 2048 8))

(defn- pooler [& {:as opts}]
  (cp/make-pooler (merge {:input-width width :cell-count 2048} opts)))
(defn- learn [p input & lateral] (cp/compute p {:input input :lateral lateral}))
(defn- infer [p input & lateral]
  (cp/compute p {:input input :lateral lateral :learn? false}))
(defn- sdr [p] (set (cp/active-cells p)))

(defn- permanences
  "Per cell with a segment: {input permanence}."
  [{:keys [connections segment-of]}]
  (let [{:keys [^longs seg-head ^longs syn-next ^longs syn-pre ^doubles syn-perm]} connections]
    (into {} (for [[cell seg] segment-of]
               [cell (loop [e (aget seg-head (long seg)) m {}]
                       (if (neg? e)
                         m
                         (recur (aget syn-next e)
                                (assoc m (aget syn-pre e) (aget syn-perm e)))))]))))

(defn- proximal
  "The one [synapses connected] pair that all active cells have."
  [p]
  (let [perms (permanences (:features p))
        rows (map perms (cp/active-cells p))
        pairs (set (map (fn [row] [(count row) (count (filter #(>= % 0.5) (vals row)))]) rows))]
    (is (= 1 (count pairs)))
    (first pairs)))

(defn- distal [p cells]
  (let [rows (for [s (cons (:internal p) (:lateral p))
                   [cell row] (permanences s) :when (and (contains? cells cell) (seq row))]
               (count row))]
    [(count rows) (reduce + rows)]))

(deftest learning-without-input-still-names-a-new-thing
  (let [p (pooler) a (learn p [])  b (learn (cp/reset a) [])]
    (is (= #{} (sdr p) (sdr (cp/reset a))))
    (is (= 40 (count (sdr a)) (count (sdr b))))
    (is (> 5 (count (set/intersection (sdr a) (sdr b)))))))

(deftest features-of-one-thing-are-learned-on-the-same-cells
  (let [p (learn (pooler) (range 40)) thing (sdr p)
        _ (is (= [20 20] (proximal p)))
        p (learn p (range 100 140))]
    (is (= thing (sdr p)))
    (is (= [40 40] (proximal p)))
    (let [p (learn p [])]
      (is (= thing (sdr p)))
      (let [p (learn (cp/reset p) (range 40))]
        (is (= 40 (count (sdr p))))
        (is (not= thing (sdr p)) "after a reset, learning starts a new thing")))))

(deftest a-learned-thing-is-recognized-and-kept-in-mind
  (let [p (-> (pooler) (learn (range 40)) (learn (range 100 140)))
        one (sdr p)
        p (-> (cp/reset p) (learn (range 1000 1040)) (learn (range 1100 1140)))
        two (sdr p)]
    (doseq [[input thing] [[(range 100 140) one] [(range 40) one]
                           [(range 1100 1140) two] [(range 1000 1040) two]]]
      (let [p (infer (cp/reset p) input)]
        (is (= thing (sdr p)))
        (is (= thing (sdr (infer p []))) "nothing sensed changes nothing")))))

(deftest cells-grow-up-to-the-sample-size
  (let [step (fn [p input synapses]
               (let [p (learn p input)] (is (= [synapses synapses] (proximal p))) p))
        opts {:initial-permanence 0.6 :permanence-decrement 0.0}]
    (-> (pooler :proximal (assoc opts :sample-size 10))
        (step (range 10) 10) (step (range 10 20) 20) (step (range 15 25) 25)
        (step (range 30) 25) (step (range 23 30) 30))
    (testing "or to every active bit without sampling"
      (-> (pooler :proximal (assoc opts :sample-size -1))
          (step (range 10) 10) (step (range 30) 30) (step (range 25 30) 30)
          (step (range 125 130) 35)))))

(deftest synapses-are-strengthened-and-weakened
  (let [near? (fn [a b] (< (abs (- a b)) 1e-5))
        check (fn [p expected]
                (doseq [c (cp/active-cells p) :let [row (get (permanences (:features p)) c)]
                        [bits perm] expected bit bits]
                  (is (near? perm (row bit)))))
        base {:sample-size 10 :connected-permanence 0.5}]
    (is (= [10 0] (proximal (learn (pooler :proximal (assoc base :initial-permanence 0.45))
                                   (range 10)))))
    (let [p (-> (pooler :proximal (assoc base :initial-permanence 0.45 :permanence-increment 0.1
                                         :permanence-decrement 0.0))
                (learn (range 10)) (learn (range 10 20)) (learn (range 15)))]
      (is (= [20 15] (proximal p)))
      (check p {(range 15) 0.55 (range 15 20) 0.45}))
    (let [p (-> (pooler :proximal (assoc base :initial-permanence 0.55 :permanence-increment 0.0
                                         :permanence-decrement 0.1))
                (learn (range 10)) (learn (range 5)))]
      (is (= [10 5] (proximal p)))
      (check p {(range 5) 0.55 (range 5 10) 0.45}))))

(deftest lateral-synapses-stay-on-one-segment-per-source
  (let [side-1 (range 100 140) side-2 (range 200 240)
        p (learn (pooler :lateral-widths [512]) (range 40) side-1)
        one (sdr p)
        _ (is (= [40 800] (distal p one)))
        p (learn p (range 40 80) side-1)
        _ (is (= [80 1600] (distal p one)) "now also the layer itself")
        p (learn p (range 80 120) side-1)
        _ (is (= [80 1600] (distal p one) (distal p (set (range 2048)))))
        p (learn (cp/reset p) (range 120 160) side-2)
        two (set/difference (sdr p) one) n (count two)]
    (is (< 35 n))
    (is (= [n (* 20 n)] (distal p two)))
    (let [p (learn p (range 160 200) side-2)]
      (is (= [(* 2 n) (* 40 n)] (distal p two)))
      (is (= [(* 2 n) (* 40 n)] (distal (learn p (range 200 240) side-2) two))))))

(def ^:private features
  [[(range 0 40) (range 40 80) (range 80 120)]
   [(range 120 160) (range 160 200) (range 200 240)]])
(def ^:private sides
  [[(range 200 240) (range 100 140)] [(range 240 280) (range 140 180)]])

(defn- two-things
  "A pooler that knows two things, and their cells. `visits` are the lateral
  inputs of successive rounds over the features."
  [visits]
  (reduce (fn [[p known] thing]
            (let [p (reduce (fn [p [side feature]]
                              (cp/compute p {:input feature :lateral side}))
                            (cp/reset p)
                            (for [side (visits thing) feature (features thing)] [side feature]))]
              [p (conj known (sdr p))]))
          [(pooler :lateral-widths [512 512]) []] [0 1]))

(deftest lateral-votes-decide-between-possible-things
  (let [[p [one two]] (two-things (fn [t] (repeat 3 (sides t))))
        both (sort (concat (get-in features [0 0]) (get-in features [1 1])))
        [side-1 side-2] (sides 0)
        p (cp/reset p)
        either (infer p both)]
    (is (= (set/union one two) (sdr either)) "an ambiguous input keeps both")
    (is (= (set/union one two) (sdr (infer either []))))
    (is (= one (sdr (infer p both side-1 []))))
    (is (= one (sdr (infer p both [] side-2))))
    (is (= one (sdr (infer p both side-1 side-2))))
    (is (= one (sdr (apply infer p (get-in features [0 0]) (sides 1))))
        "what is sensed wins over what others say")
    (is (= one (sdr (infer either [] side-1 side-2)))
        "votes decide later, without new input")))

(deftest lateral-sources-learned-at-different-times-all-count
  (let [[p [one _]] (two-things (fn [t] (concat (repeat 3 [((sides t) 0) []])
                                                (repeat 3 [[] ((sides t) 1)]))))
        both (sort (concat (get-in features [0 0]) (get-in features [1 1])))
        p (cp/reset p)]
    (is (= one (sdr (infer p both (get-in sides [0 0]) []))))
    (is (= one (sdr (infer p both [] (get-in sides [0 1])))))))

(defn- pattern [r] (vec (sort (rng/sample-indices r 4096 40))))

(deftest two-unsure-columns-settle-it-together
  (let [r (rng/make-rng 5)
        ;; three things, five patterns each, for two columns
        things (vec (repeatedly 3 (fn [] (vec (repeatedly 5 (fn [] [(pattern r) (pattern r)]))))))
        step (fn [ps inputs learn?]
               (let [active (mapv cp/active-cells ps)]
                 (mapv #(cp/compute (ps %) {:input (inputs %) :lateral [(active (- 1 %))]
                                            :learn? learn?}) [0 1])))
        make #(cp/make-pooler {:input-width 4096 :lateral-widths [4096] :seed %})
        [ps known] (reduce (fn [[ps known] thing]
                             (let [ps (reduce #(step %1 %2 true) (mapv cp/reset ps)
                                              (apply concat (repeat 3 thing)))]
                               [ps (conj known (mapv sdr ps))]))
                           [[(make 1) (make 2)] []] things)
        [a b c] known
        mix (fn [x y] (vec (sort (set (concat x y)))))
        sensed [(mix (get-in things [0 1 0]) (get-in things [1 1 0]))
                (mix (get-in things [1 2 1]) (get-in things [2 2 1]))]
        first-look (step (mapv cp/reset ps) sensed false)
        second-look (step first-look sensed false)]
    (is (= [(set/union (a 0) (b 0)) (set/union (b 1) (c 1))] (mapv sdr first-look))
        "one column thinks A or B, the other B or C")
    (doseq [i [0 1] :let [now (sdr (second-look i))]]
      (is (>= 5 (count (set/difference now (b i)))))
      (is (<= 35 (count (set/intersection now (b i))))))))

(deftest online-learning-recognizes-before-it-learns
  (let [p (pooler :online-learning? true :inertia-factor 0.0)
        study (fn [p] (reduce learn p [(range 40) (range 40 80) (range 40) (range 40 80)]))
        p (study p) one (sdr p)
        again (learn (cp/reset p) (range 40))]
    (is (= 40 (count one)))
    (is (= one (sdr again)) "a known thing is not learned twice")
    (is (not= one (sdr (learn (cp/reset p) (range 500 540)))) "an unknown one is new")))

(deftest a-copy-carries-on-the-same
  (let [p (-> (pooler) (learn (range 40)) (learn (range 40 80)))
        copy (arrays/clone-value p)
        play (fn [p] (reductions learn p [(range 100 140) (range 40) (range 200 240)]))
        copied (vec (play copy))]
    (is (= (mapv cp/active-cells (play p)) (mapv cp/active-cells copied)))
    (is (= (sdr p) (sdr (infer (cp/reset (last copied)) (range 40)))))))

;; --- recall targets of issue #55 ---------------------------------------------

(defn- blur
  "The pattern with a fifth of its bits replaced."
  [r pattern]
  (let [kept (set (rng/sample-vector r pattern 32))]
    (loop [s kept] (if (= 40 (count s)) (vec (sort s))
                       (recur (conj s (rng/next-int! r 4096)))))))

(defn- study [p things]
  (reduce (fn [[p known] thing]
            (let [p (reduce learn (cp/reset p) thing)]
              [p (conj known (cp/active-cells p))]))
          [p []] things))

(defn- found? [p cells] (<= 0.9 (cp/overlap p cells)))

(deftest a-hundred-things-are-recalled-from-part-of-their-features
  (doseq [seed [0]]
    (let [r (rng/make-rng (+ 100 seed))
          ;; every feature belongs to about ten things
          pool (vec (repeatedly 100 #(pattern r)))
          thing (fn [] (mapv pool (rng/sample-indices r 100 10)))
          things (vec (repeatedly 200 thing))
          look (fn [p cues] (reduce infer (cp/reset p) cues))
          rate (fn [p known cue]
                 (/ (count (filter (fn [i] (found? (look p (cue (things i))) (known i))) (range 100))) 100.0))
          half #(rng/sample-vector r % 5)
          noisy #(mapv (partial blur r) %)
          [p known] (study (cp/make-pooler {:input-width 4096 :seed seed}) (take 100 things))
          before (rate p known half)]
      (is (<= 0.95 before) "half of the features")
      (is (<= 0.95 (rate p known noisy)) "a fifth of the bits wrong")
      (testing "several candidates at first, one in the end"
        (let [candidates (fn [p] (set (filter #(found? p (known %)) (range 100))))
              looks (for [i (range 0 100 5)]
                      (map candidates (rest (reductions infer (cp/reset p) (things i)))))]
          (is (every? #(< 1 (count (first %))) looks))
          (is (= (map hash-set (range 0 100 5)) (map last looks)))))
      (testing "something never seen is unknown, and never taken for a known thing"
        (let [looks (repeatedly 100 #(infer (cp/reset p) (pattern r)))]
          (is (<= 95 (count (remove cp/recognized? looks))))
          (is (not-any? (fn [p] (some #(found? p %) known)) looks))))
      (testing "a hundred more things do not push out the first"
        (let [[p _] (study p (drop 100 things))]
          (is (<= (- before 0.05) (rate p known half))))))))
