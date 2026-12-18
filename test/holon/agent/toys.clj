(ns holon.agent.toys
  "Small in-process seek/avoid environments for the agent layers: contextual
  delayed seek/avoid (T1), delayed-credit T-maze (T2), contingency flip (T4),
  teacher feedback (T7) and TM cue-dependent context (T8). No Doom code."
  (:require [holon.agent.credit :as credit]
            [holon.agent.policy :as p]
            [holon.columns.temporal-memory :as tm]
            [holon.rng :as rng]
            [holon.sdr :as sdr]))

;; --- T1 contextual seek/avoid, delayed 3 steps -------------------------------------------

(def t1-n-inputs 48)
(def t1-decoration 3)

(defn- t1-ctx-bits [c] (mapv #(+ (* 8 c) %) (range 4)))
(defn- t1-ctx-base [c] (long-array (t1-ctx-bits c)))
(defn- t1-phi [c r]
  (long-array (sort (distinct (concat (t1-ctx-bits c)
                                      (repeatedly 2 #(+ 32 (rng/next-int! r 16))))))))

(defn- t1-reward [c a]
  (cond
    (= a (mod c 3)) 1.0
    (= a (mod (inc c) 3)) -1.0
    :else 0.0))

(defn t1-train
  [{:keys [steps seed lambda eta gamma tau delay]
    :or {steps 6000 seed 3 lambda 0.8 eta 0.05 gamma 0.95 tau 1.0 delay 3}}]
  (let [pol (p/make-policy [{:id :act :actions 3}] t1-n-inputs
                            {:eta eta :lambda lambda :gamma gamma :tau tau
                             :trace-cap 512 :trace-prune 1e-5})
        r (rng/make-rng seed)]
    (loop [pol pol q [] i 0]
      (if (< i steps)
        (let [c (rng/next-int! r 3)
              [pol' out] (p/act! pol (t1-phi c r) r)
              a (first (:actions out))
              q (conj q [c a])
              [pol'' q'] (if (>= (count q) (inc delay))
                           (let [[pc pa] (first q)]
                             [(p/update! pol' (t1-reward pc pa))
                              (subvec q 1)])
                           [pol' q])]
          (recur pol'' q' (inc i)))
        pol))))

(defn t1-probs [pol]
  (into {}
        (for [c (range 3)]
          [c (vec (first (p/probabilities pol (t1-ctx-base c))))])))

;; --- T2 delayed-credit T-maze ------------------------------------------------------------

(defn t2-train
  [{:keys [trials seed lambda eta gamma tau]
    :or {trials 800 seed 9 lambda 0.9 eta 0.15 gamma 1.0 tau 1.0}}]
  (let [pol (p/make-policy [{:id :act :actions 2}] 4
                            {:eta eta :lambda lambda :gamma gamma :tau tau
                             :trace-cap 64 :trace-prune 1e-5})
        r (rng/make-rng seed)]
    (loop [pol pol i 0 start-a 0]
      (if (< i (* 4 trials))
        (let [k (mod i 4)
              [pol' out] (p/act! pol (long-array [k]) r)
              a (first (:actions out))
              [pol'' start-a'] (if (= k 0)
                                 [pol' a]
                                 (if (= k 3)
                                   [(p/update! pol' (if (= start-a 0) 1.0 -1.0))
                                    start-a]
                                   [pol' start-a]))]
          (recur pol'' (inc i) start-a'))
        pol))))

(defn t2-start-probs [pol]
  (vec (first (p/probabilities pol (long-array [0])))))

;; --- T4 contingency flip -----------------------------------------------------------------

(defn t4-flip
  [{:keys [phase1 phase2 seed eta lambda gamma tau]
    :or {phase1 400 phase2 1200 seed 5 eta 0.08 lambda 0.7 gamma 0.95 tau 1.0}}]
  (let [phi (long-array [0 1])
        mk (fn [] (p/make-policy [{:id :act :actions 2}] 2
                                     {:eta eta :lambda lambda :gamma gamma :tau tau
                                      :trace-cap 32 :trace-prune 1e-5}))
        r (rng/make-rng seed)
        reward (fn [best a] (if (= a best) 1.0 -1.0))
        train (fn [pol n best]
                (loop [pol pol i 0]
                  (if (< i n)
                    (let [[pol' out] (p/act! pol phi r)
                          a (first (:actions out))]
                      (recur (p/update! pol' (reward best a)) (inc i)))
                    pol)))
        p (train (mk) phase1 0)
        before (vec (first (p/probabilities p phi)))
        p' (train p phase2 1)
        after (vec (first (p/probabilities p' phi)))]
    {:before before :after after}))

;; --- T7 teacher feedback only ------------------------------------------------------------

(defn t7-train
  [{:keys [steps seed eta lambda gamma tau]
    :or {steps 1800 seed 7 eta 0.1 lambda 0.7 gamma 0.9 tau 1.0}}]
  (let [pol (p/make-policy [{:id :act :actions 2}] 1
                            {:eta eta :lambda lambda :gamma gamma :tau tau
                             :trace-cap 32 :trace-prune 1e-5})
        cr (credit/make-credit {:w-drive 0.0 :w-env 0.0 :w-feedback 1.0
                                :scale-rate 0.1 :scale-floor 1.0})
        r (rng/make-rng seed)
        phi (long-array [0])]
    (loop [pol pol cr cr i 0]
      (if (< i steps)
        (let [[pol' out] (p/act! pol phi r)
              a (first (:actions out))
              [cr' delta] (credit/compose cr {:feedback (if (= a 0) 1.0 -1.0)})]
          (recur (p/update! pol' delta) cr' (inc i)))
        pol))))

(defn t7-probs [pol]
  (vec (first (p/probabilities pol (long-array [0])))))

;; --- T8 cue-dependent context via temporal memory ----------------------------------------

(def t8-params
  {:column-count 64 :cells-per-column 4 :min-threshold 4
   :activation-threshold 4 :reduced-basal-threshold 4 :sample-size 10
   :initial-permanence 0.21 :connected-permanence 0.5
   :permanence-increment 0.1 :permanence-decrement 0.1 :seed 42})

(def t8-cue-a (long-array [0 1 2 3]))
(def t8-cue-b (long-array [8 9 10 11]))
(def t8-probe (long-array [24 25 26 27]))

(defn t8-train
  [{:keys [trials seed eta lambda gamma tau]
    :or {trials 700 seed 11 eta 0.08 lambda 0.7 gamma 0.9 tau 1.0}}]
  (let [pol (p/make-policy [{:id :act :actions 2}] 256
                            {:eta eta :lambda lambda :gamma gamma :tau tau
                             :trace-cap 2048 :trace-prune 1e-5})
        r (rng/make-rng seed)
        tm0 (reduce (fn [m i]
                      (-> m
                          (tm/compute (if (even? i) t8-cue-a t8-cue-b) nil nil true)
                          (tm/compute t8-probe nil nil true)))
                    (tm/sequence-memory t8-params) (range 20))]
    (loop [pol pol m tm0 i 0]
      (if (< i trials)
        (let [a? (even? i)
              m (-> m
                    (tm/compute (if a? t8-cue-a t8-cue-b) nil nil true)
                    (tm/compute t8-probe nil nil true))
              phi (tm/get-active-cells m)
              [pol' out] (p/act! pol phi r)
              a (first (:actions out))
              want (if a? 0 1)
              reward (if (= a want) 1.0 -1.0)]
          (recur (p/update! pol' reward) m (inc i)))
        [pol m]))))

(defn t8-eval
  "Accuracy over alternating cue/probe inference steps (no learning)."
  [[pol m] n]
  (loop [m m i 0 ok 0]
    (if (< i n)
      (let [a? (even? i)
            m (-> m
                  (tm/compute (if a? t8-cue-a t8-cue-b) nil nil false)
                  (tm/compute t8-probe nil nil false))
            phi (tm/get-active-cells m)
            probs ^doubles (first (p/probabilities pol phi))
            a (if (>= (aget probs 1) (aget probs 0)) 1 0)
            want (if a? 0 1)]
        (recur m (inc i) (if (= a want) (inc ok) ok)))
      (/ (double ok) (double n)))))
