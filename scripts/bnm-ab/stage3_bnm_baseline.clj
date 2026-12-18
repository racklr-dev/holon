;; Stage 3 bnm baseline lane. Run through run-bnm-baseline.sh in a temp
;; work dir on the bnm checkout classpath; this file is not on holon's
;; classpath and does not modify the bnm checkout.
(require '[bnm.train :as train])

(def v4-q-config
  {:bin-days 7
   :decays [0.6 0.97]
   :forget 0.99
   :level-discount 0.95
   :prior-weight 8.0
   :share {:mu 0.8
           :self-same 0.6 :self-cross 0.01
           :parent-same 0.05 :parent-cross 0.002
           :neighbor-same 0.03 :neighbor-cross 0.001}
   :scale-split [0.4 0.6]
   :blend-forget 0.95
   :disp-rate 0.02
   :max-growth 20.0
   :max-branching 0.95
   :param-uncertainty true
   :pooling true
   :level-noise 0.0
   :bottom-up #{:country}
   :spread-mode :symmetric
   :scale 1000.0})

(defn env-or [k default]
  (or (System/getenv k) default))

(train/run {:sources (env-or "BNM_AB_STAGE3_SOURCES" "gdelt")
            :from (env-or "BNM_AB_STAGE3_FROM" "2023")
            :to (env-or "BNM_AB_STAGE3_TO" "2026")
            :eval-from (env-or "BNM_AB_STAGE3_EVAL_FROM" "2024")
            :eval-to (env-or "BNM_AB_STAGE3_EVAL_TO" "2026")
            :every (env-or "BNM_AB_STAGE3_EVERY" "13")
            :sims (env-or "BNM_AB_STAGE3_SIMS" "100")
            :config (pr-str v4-q-config)
            :name (env-or "BNM_AB_STAGE3_NAME" "q-subset")})
