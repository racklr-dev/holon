(ns holon.agent.semimarkov-failure
  "Single-decay failed option update composed from semimarkov public row
  operations so interrupts/boundary failures decay failure/damage once."
  (:require [holon.agent.semimarkov :as sm]
            [holon.canonical :as canon]))

(set! *unchecked-math* true)

(defn- invalid! [msg data]
  (throw (ex-info msg (merge {:error :invalid-semimarkov} data))))

(defn observe-failed-option
  "Decay one row once by model :forget, then bump transition/outcome/duration
  and add one failure plus damage without a second decay."
  [model {:keys [state oid next-state outcome tau damage]}]
  (when-not (canon/finite-number? damage)
    (invalid! "damage must be finite" {:damage damage}))
  (let [f (double (or (:forget model) 0.99))
        m0 (sm/forget-row model state oid f)
        m1 (assoc m0 :forget 1.0)
        m2 (-> m1
               (sm/update-transition state oid next-state)
               (sm/update-outcome state oid outcome)
               (sm/update-duration state oid tau)
               (sm/record-failure state oid (double damage))
               (update :observations #(inc (long (or % 0)))))]
    (assoc m2 :forget f)))
