(ns holon.bench.unified
  "A larger run of the unified streaming loop: a pretrained GLA expert,
  temporal-memory and delta experts, controller active-set routing, online
  scope discovery and runtime lattice nodes, all on one synthetic token
  stream."
  (:require [holon.controller :as ctl]
            [holon.memory.gla :as gla]
            [holon.model.unified :as unified]))

(defn run-bench
  "Train the GLA expert, then stream `epochs` passes of `seqs` through the
  unified loop with a controller budget of `max-experts`. Returns stats plus
  elapsed milliseconds."
  [{:keys [vocab seqs gla-epochs steps epochs max-experts seed]
    :or {vocab 12 gla-epochs 300 steps 16 epochs 30 max-experts 2 seed 101}}]
  (let [gla-model (reduce (fn [m _]
                            (reduce (fn [m s]
                                      (:model (gla/train-step! m s {:lr 0.05})))
                                    m seqs))
                          (gla/init-model {:vocab vocab :d-in 8 :d-k 6 :d-v 4 :seed 5})
                          (range gla-epochs))
        u0 (unified/make-unified
            {:hybrid-opts {:vocab vocab :seed seed :gla gla-model
                           :controller (ctl/make-controller
                                        {:max-experts max-experts
                                         :uncertainty-weight 0.0 :cost-weight 0.0})}
             :scope-opts {:n 128 :fine-threshold 0.7 :coarse-threshold 0.25 :alpha 0.1}
             :lattice-cfg {:channels 1 :decays [0.5 0.93] :forget 0.995
                           :level-discount 0.95 :prior-weight 6.0
                           :share {:mu 0.8 :self-same 0.6 :self-cross 0.01
                                   :parent-same 0.05 :parent-cross 0.002
                                   :neighbor-same 0.08 :neighbor-cross 0.001}
                           :scale-split [0.6 0.4] :max-branching 0.95}})
        t0 (System/nanoTime)
        res (unified/run u0 seqs epochs)
        ms (/ (- (System/nanoTime) t0) 1e6)
        model (get-in res [:unified :runtime :model])]
    (assoc res :ms ms :model-nodes (count (:nodes model)))))
