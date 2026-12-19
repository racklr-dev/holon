(require '[holon.agent.features :as features]
         '[holon.sensory :as sensory]
         '[holon.sensory.audio :as audio]
         '[holon.sensory.network :as network]
         '[holon.sensory.visual :as visual])

(def frame
  (vec (for [y (range 6) x (range 8)]
         (if (< x 4) 0.1 0.9))))

(def tone
  (vec (for [i (range 32)]
         (* 0.6 (Math/sin (/ (* 2.0 3.141592653589793 440.0 (double i)) 8000.0))))))

(def pipeline
  (sensory/make-pipeline
   [{:id :cam :adapter (visual/adapter {:width 8 :height 6 :grid [4 3]
                                        :buckets 4})}
    {:id :mic :adapter (audio/adapter {:frame-size 32 :hop 16 :bands 4
                                       :buckets 4})}
    {:id :sig :adapter (network/sample-adapter {:buckets 4
                                                :value-range [0.0 10.0]})}]))

(let [[p1 fused] (sensory/pipeline-observe
                  pipeline {:cam frame :mic tone :sig [2.0 4.0 6.0 8.0]})
      fused (sensory/fuse-context fused {:scalars {:need-level 0.5}})
      space (features/make-space
             (sensory/observation->feature-blocks
              fused {:extra-blocks [{:id :need-level :kind :scalar
                                     :scalar {:min 0.0 :max 1.0 :w 5 :buckets 5}}]}))
      phi (sensory/observation->features fused space)]
  (println {:sensor (:sensor fused)
            :step (:step fused)
            :modalities (:modalities fused)
            :blocks (:block-order fused)
            :feature-count (alength ^longs phi)
            :pipeline-step (:step p1)}))
