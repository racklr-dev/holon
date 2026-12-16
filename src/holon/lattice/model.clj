(ns holon.lattice.model
  "A lattice of interacting dynamic-GLM nodes, learned online by EM with
  forgetting under Gamma priors, adapted from bayesian-news-model's
  bnm.model (AGPL-3.0) to arbitrary channels and scopes.

  Every node has C channels and predicts its next-bin counts from

      own(c) = mu(c) + sum over sources j, scales s, source channels c'
                         alpha(c, j, s, c') * h_j(s, c')

  where h_j are the source's fast and slow exponential histories. Sources
  are declared as :self, :parent (top-down context) or :neighbor (lateral
  interaction); each kind has its own prior share, so a link is bought with
  evidence. Learning is online EM: observed counts are split among the
  baseline and sources in proportion to their contributions (E step), and
  enough statistics are discounted by :forget before mu and alpha are
  recomputed as posterior means under centred scale-free Gamma priors
  (M step). A baseline level-discount keeps the baseline a local level.
  `predict-rates` caps excitation at :max-branching times the typical rate
  (excess moved to the baseline), and `forecast` draws parameters from
  approximate Gamma posteriors and counts from Poisson."
  (:require [augur.math :as m]))

(set! *unchecked-math* true)

(def defaults
  {:channels 6
   :decays [0.6 0.97]
   :forget 0.99
   :level-discount 0.95
   :prior-weight 8.0
   :share {:mu 0.8
           :self-same 0.6 :self-cross 0.01
           :parent-same 0.05 :parent-cross 0.002
           :neighbor-same 0.03 :neighbor-cross 0.001}
   :scale-split [0.4 0.6]
   :max-growth 20.0
   :max-branching 0.95
   :shock-sd 0.0})

(defn- merge-config [config]
  (merge-with (fn [a b] (if (and (map? a) (some? b)) (merge a b) b)) defaults config))

(defn- kind-shares [cfg kind]
  (let [s (:share cfg)]
    (case kind
      :self [(:self-same s) (:self-cross s)]
      :parent [(:parent-same s) (:parent-cross s)]
      :neighbor [(:neighbor-same s) (:neighbor-cross s)])))

(defn- fill-prior!
  [node cfg ^long C ^long S ^long sc]
  (let [k (long (:k node))
        ^doubles prior (:prior node)
        ^doubles mu-share (:mu-share node)
        decays-count S
        scale-split (:scale-split cfg)
        kinds (:kinds node)]
    (dotimes [c C]
      (aset mu-share c (double (get-in cfg [:share :mu])))
      (dotimes [j k]
        (let [[same cross] (kind-shares cfg (nth kinds j))]
          (dotimes [s S]
            (dotimes [c2 C]
              (aset prior (+ (* (long c) k sc) (* (long j) sc) (* (long s) C) c2)
                    (double (* (nth scale-split s) (if (= c c2) same cross))))))))
      (let [row-start (* (long c) k sc)
            total (loop [i 0 acc 0.0]
                    (if (< i (* k sc))
                      (recur (inc i) (+ acc (aget prior (+ row-start i))))
                      acc))
            f (/ (- 1.0 (aget mu-share c)) (Math/max 1e-12 total))]
        (dotimes [i (* k sc)]
          (aset prior (+ row-start i) (* f (aget prior (+ row-start i)))))))
    node))

(declare refresh!)

(defn create
  "A fresh model over `structure`:
    {:nodes [{:id \"a\" :level 0 :parents [...] :neighbors [...] :children [...]} ...]}"
  ([structure] (create structure {}))
  ([structure config]
   (let [cfg (merge-config config)
         C (long (:channels cfg))
         S (count (:decays cfg))
         sc (* S C)
         nodes (vec (:nodes structure))
         index (into {} (map-indexed (fn [i n] [(:id n) i]) nodes))
         built
         (mapv (fn [i n]
                 (let [id (:id n)
                       has? #(contains? index %)
                       srcs (into [[id :self]]
                                  (concat (map (fn [p] [p :parent]) (filter has? (:parents n)))
                                          (map (fn [p] [p :neighbor]) (filter has? (:neighbors n)))))
                       k (count srcs)
                       src (int-array (map (comp index first) srcs))
                       node {:id id
                             :level (:level n)
                             :children (vec (:children n))
                             :sources (mapv first srcs)
                             :kinds (mapv second srcs)
                             :src src
                             :k k
                             :prior (double-array (* C k sc))
                             :mu-share (double-array C)
                             :h (double-array sc)
                             :last (double-array C)
                             :ybar (double-array C)
                             :mu (double-array C)
                             :smu (double-array C)
                             :tmu (double-array C)
                             :alpha (double-array (* C k sc))
                             :sa (double-array (* C k sc))
                             :ta (double-array (* k sc))
                             :r (double-array C)
                             :lam-own (double-array C)
                             :lam (double-array C)
                             :disp (double-array C)}]
                   (fill-prior! node cfg C S sc)
                   node))
               (range) nodes)]
     (let [model {:config cfg :index index :nodes built :bin -1
                  :stats {:bins 0 :se 0.0 :points 0}}]
       (refresh! model)
       model))))

(defn- refresh-node!
  [model node]
  (let [cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        w (double (:prior-weight cfg))
        src (:src node)
        k (long (:k node))
        nodes (:nodes model)
        ^doubles ybar (:ybar node)
        ^doubles mu (:mu node)
        ^doubles smu (:smu node)
        ^doubles tmu (:tmu node)
        ^doubles h (:h node)
        ^doubles mu-share (:mu-share node)
        ^doubles any (:alpha node)
        ^doubles sa (:sa node)
        ^doubles ta (:ta node)
        ^doubles prior (:prior node)]
    ;; baseline: Gamma posterior centred on the fast-history local level
    (dotimes [c C]
      (aset mu c (/ (+ (* (aget mu-share c) (aget h c) w) (aget smu c))
                    (+ w (aget tmu c)))))
    ;; excitation weights: per target channel, source, scale, source channel
    (dotimes [c C]
      (let [yb (aget ybar c)
            floor (+ 1e-6 (* 0.1 yb))]
        (dotimes [j k]
          (let [src-node (nodes (aget src j))
                ^doubles sybar (:ybar src-node)]
            (dotimes [q sc]
              (let [i (+ (* (long c) k sc) (* (long j) sc) (long q))
                    sb (Math/max (aget sybar (mod (long q) C)) floor)]
                (aset any i (/ (+ (* (aget prior i) yb w) (aget sa i))
                               (+ (* w sb) (aget ta (+ (* (long j) sc) (long q)))))))))))))
  node)

(defn refresh!
  "Recompute every node's mu and alpha from sufficient statistics."
  [model]
  (doseq [node (:nodes model)] (refresh-node! model node))
  model)

(defn- histories [model]
  (mapv :h (:nodes model)))

(defn- predict-node!
  [model node hs]
  (let [cfg (:config model)
        C (long (:channels cfg))
        sc (* (count (:decays cfg)) C)
        k (long (:k node))
        src (:src node)
        ^doubles alpha (:alpha node)
        ^doubles mu (:mu node)
        ^doubles out (:lam-own node)]
    (dotimes [c C]
      (let [base (* (long c) k sc)]
        (loop [j 0 acc (aget mu c)]
          (if (< j k)
            (let [^doubles sh (nth hs (aget src j))
                  off (+ base (* (long j) sc))]
              (recur (inc j)
                     (loop [q 0 acc acc]
                       (if (< q sc)
                         (recur (inc q) (+ acc (* (aget alpha (+ off q)) (aget sh q))))
                         acc))))
            (aset out c (Math/max 0.0 acc))))))
    (System/arraycopy ^doubles (:lam-own node) 0 ^doubles (:lam node) 0 C))
  node)

(defn observe!
  "Feed one bin: `obs` maps node id -> double-array of per-channel counts
  (values for channels are normalized or raw, consistently). Nodes absent
  saw zero. Predicts, learns by online EM, advances histories and refreshes.
  Returns the model (arrays updated in place)."
  [model ^long bin obs]
  (let [cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        nodes (:nodes model)
        index (:index model)
        n (count nodes)
        zeros (double-array C)
        ys (object-array n)
        _ (do (doseq [[id arr] obs]
                (when-let [i (index id)] (aset ys i arr)))
              (dotimes [i n] (when (nil? (aget ys i)) (aset ys i zeros))))
        hs (histories model)
        rho (double (:forget cfg))
        level-rho (double (:level-discount cfg))
        decays (:decays cfg)]
    ;; predictions before update
    (doseq [node nodes] (predict-node! model node hs))
    ;; learn each node from fixed inputs into its own arrays
    (let [se (loop [i 0 se 0.0]
               (if (< i n)
                 (let [node (nodes i)
                       ^doubles y (aget ys i)
                       ^doubles own (:lam-own node)
                       ^doubles r (:r node)
                       ^doubles alpha (:alpha node)
                       ^doubles sa (:sa node)
                       ^doubles ta (:ta node)
                       ^ints src (:src node)
                       k (long (:k node))
                       ^doubles smu (:smu node)
                       ^doubles tmu (:tmu node)
                       ^doubles mu (:mu node)
                       ^doubles ybar (:ybar node)]
                   (dotimes [c C]
                     (aset r c (/ (aget y c) (Math/max 1e-9 (aget own c)))))
                   ;; baseline E step
                   (dotimes [c C]
                     (aset smu c (+ (* level-rho (aget smu c)) (* (aget r c) (aget mu c))))
                     (aset tmu c (+ (* level-rho (aget tmu c)) 1.0)))
                   ;; source E steps
                   (dotimes [j k]
                     (let [^doubles sh (nth hs (aget src j))
                           joff (* j sc)]
                       (dotimes [q sc]
                         (let [hq (aget sh q)]
                           (aset ta (+ joff q) (+ (* rho (aget ta (+ joff q))) hq))
                           (when (not= hq 0.0)
                             (dotimes [c C]
                               (let [idx (+ (* (long c) k sc) joff q)]
                                 (aset sa idx (+ (* rho (aget sa idx))
                                                 (* (aget r c) (aget alpha idx) hq))))))))))
                   ;; running mean
                   (dotimes [c C]
                     (aset ybar c (+ (* rho (aget ybar c)) (* (- 1.0 rho) (aget y c)))))
                   (let [e (loop [c 0 acc 0.0]
                             (if (< c C)
                               (let [diff (- (Math/log1p (aget y c))
                                             (Math/log1p (Math/max 0.0 (aget own c))))]
                                 (recur (inc c) (+ acc (* diff diff))))
                               acc))]
                     (recur (inc i) (+ se e))))
                 se))]
      ;; advance histories only after every node has learned from the old ones
      (dotimes [i n]
        (let [node (nodes i)
              ^doubles y (aget ys i)
              ^doubles h (:h node)]
          (dotimes [s S]
            (let [d (double (nth decays s))
                  off (* s C)]
              (dotimes [c C]
                (aset h (+ off c)
                      (+ (* d (aget h (+ off c))) (* (- 1.0 d) (aget y c)))))))
          (System/arraycopy y 0 ^doubles (:last node) 0 C)))
      (refresh! model)
      (assoc model
             :bin bin
             :stats (-> (:stats model)
                        (update :bins inc)
                        (update :se + se)
                        (update :points + (* n C)))))))

(defn- project-node
  "Projected [mu-copy alpha-copy] for one node: excitation capped at
  max-branching, excess moved into the baseline."
  [model node]
  (let [cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        nodes (:nodes model)
        k (long (:k node))
        ^ints src (:src node)
        ^doubles alpha (:alpha node)
        ^doubles ybar (:ybar node)
        cap (double (:max-branching cfg))
        mu-c (double-array C)
        alpha-c (double-array alpha)]
    (System/arraycopy ^doubles (:mu node) 0 mu-c 0 C)
    (dotimes [c C]
      (let [total (loop [j 0 acc 0.0]
                    (if (< j k)
                      (let [^doubles sybar (:ybar (nodes (aget src j)))
                            base (+ (* (long c) k sc) (* (long j) sc))]
                        (recur (inc j)
                               (loop [q 0 acc acc]
                                 (if (< q sc)
                                   (recur (inc q)
                                          (+ acc (* (aget alpha (+ base q))
                                                    (aget sybar (mod q C)))))
                                   acc))))
                      acc))
            share (/ total (Math/max 1e-9 (aget ybar c)))]
        (when (> share cap)
          (let [f (/ cap share)
                row (* (long c) k sc)]
            (dotimes [i (* k sc)]
              (aset alpha-c (+ row i) (* f (aget alpha-c (+ row i)))))
            (aset mu-c c (+ (aget mu-c c) (* (- share cap) (aget ybar c))))))))
    [mu-c alpha-c]))

(defn predict-rates
  "Projected one-step-ahead rates for every node, map id -> double-array."
  [model]
  (let [cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        nodes (:nodes model)
        max-growth (double (:max-growth cfg))
        hs (histories model)
        n (count nodes)
        projected (mapv (fn [node] (project-node model node)) nodes)]
    (into {}
          (for [i (range n)]
            (let [node (nodes i)
                  pair (projected i)
                  ^doubles mu-c (nth pair 0)
                  ^doubles alpha-c (nth pair 1)
                  k (long (:k node))
                  ^ints src (:src node)
                  out (double-array C)]
              (dotimes [c C]
                (let [base (* (long c) k sc)
                      v (loop [j 0 acc (aget mu-c c)]
                          (if (< j k)
                            (let [^doubles sh (nth hs (aget src j))
                                  off (+ base (* (long j) sc))]
                              (recur (inc j)
                                     (loop [q 0 acc acc]
                                       (if (< q sc)
                                         (recur (inc q)
                                                (+ acc (* (aget alpha-c (+ off q)) (aget sh q))))
                                         acc))))
                            acc))
                      ^doubles ybar (:ybar node)]
                  (aset out c (Math/min (Math/max 0.0 v)
                                        (* max-growth (+ 1.0 (aget ybar c)))))))
              [(:id node) out])))))

(defn source-weight
  "Total learned excitation from `source-id` to node `id` on channel pair
  (target-c, source-c), summed over time scales. For inspecting the learned
  interaction graph."
  ^double [model id source-id ^long target-c ^long source-c]
  (let [cfg (:config model)
        C (long (:channels cfg))
        S (count (:decays cfg))
        sc (* S C)
        node (get (:nodes model) ((:index model) id))
        j (.indexOf ^java.util.List (vec (:sources node)) source-id)]
    (if (neg? j)
      0.0
      (let [k (long (:k node))
            ^doubles alpha (:alpha node)]
        (loop [s 0 acc 0.0]
          (if (< s S)
            (recur (inc s)
                   (+ acc (aget alpha (+ (* (long target-c) k sc) (* (long j) sc) (* (long s) C) source-c))))
            acc))))))

(defn forecast
  "One-step Monte Carlo forecast per node: map id -> {:mean [C means]
  :p-any [C P(count>0)] :lo [..] :hi [..]}. Draws a Gamma rate multiplier
  (shape = evidence, mean 1) and a Poisson count per simulation."
  ([model] (forecast model {}))
  ([model {:keys [sims seed] :or {sims 200 seed 1}}]
   (let [cfg (:config model)
         C (long (:channels cfg))
         rates (predict-rates model)
         g (m/rng seed)
         sims (long sims)]
     (into {}
           (for [node (:nodes model)]
             (let [id (:id node)
                   ^doubles lam (get rates id)
                   ^doubles tmu (:tmu node)
                   w (double (:prior-weight cfg))
                   samples (object-array C)]
               (dotimes [c C]
                 (let [evidence (Math/max 1.0 (+ w (aget tmu c)))
                       arr (double-array sims)]
                   (dotimes [k sims]
                     (let [mult (m/gamma! g evidence (/ 1.0 evidence))
                           cnt (m/poisson! g (* (aget lam c) mult))]
                       (aset arr k (double cnt))))
                   (aset samples c arr)))
               (let [means (double-array C)
                     p-any (double-array C)
                     lo (double-array C)
                     hi (double-array C)]
                 (dotimes [c C]
                   (let [^doubles a (aget samples c)
                         s (loop [k 0 acc 0.0]
                             (if (< k sims) (recur (inc k) (+ acc (aget a k))) acc))
                         any (loop [k 0 cnt 0]
                               (if (< k sims) (recur (inc k) (if (pos? (aget a k)) (inc cnt) cnt)) cnt))
                         sorted (java.util.Arrays/copyOf a (int sims))]
                     (java.util.Arrays/sort sorted)
                     (aset means c (/ s (double sims)))
                     (aset p-any c (/ (double any) (double sims)))
                     (aset lo c (aget sorted (quot sims 10)))
                     (aset hi c (aget sorted (quot (* 9 sims) 10)))))
                 [id {:mean means :p-any p-any :lo lo :hi hi}])))))))
