(ns bnm.core
  "bnm-compat: a bnm.core-compatible facade whose inference, learning and
  forecasting run through the generic Holon lattice engine. Drop-in for a
  host like newsroom; storage interoperates with bnm.store/ModelStore
  including save-what-changed and transparent conversion of legacy bnm
  format-3 snapshots on load."
  (:refer-clojure :exclude [load])
  (:require [bnm-compat.adapter :as adapter]
            [bnm-compat.outlook :as outlook]
            [bnm-compat.state :as state]
            [bnm-compat.store :as store]))

(def compat-facade
  "Marker so tests can assert the compat bnm.core is the one loaded."
  true)

(defn create
  "An empty model. `config` overrides bnm defaults, plus :structure-opts
  for bnm.structure/build and :restructure-every (bins)."
  ([] (create {}))
  ([config] (state/create config)))

(defn restructure
  "Rebuilds the structure from recent volumes, keeping what was learned."
  [m]
  (state/restructure m))

(defn add-events
  "Adds a batch of normalized events from `source`. Returns the model."
  [m source events]
  (state/add-events m source events))

(defn add-coverage
  "Records that `source` covered `days` (yyyymmdd). Returns the model."
  [m source days]
  (state/add-coverage m source days))

(defn flush-bins
  "Learns from every buffered bin, including the newest, incomplete one."
  [m]
  (state/flush-bins m))

(defn label
  "A readable name for node `id`."
  [id]
  (adapter/label id))

(defn outlook
  "A forecast summarized for reading (same row shape as bnm.core/outlook)."
  ([m] (outlook m {}))
  ([m opts] (outlook/outlook m opts)))

(defn register
  "The model keeping `outlook` as the forecast of the period it covers,
  when it covers exactly one."
  [m rows]
  (outlook/register m rows))

(defn period-eve?
  "Whether the model's last learned bin is the eve of a period not yet
  registered."
  [m]
  (outlook/period-eve? m))

(defn record
  "How the model's registered forecasts have scored, by node kind and
  channel, pooled over the last periods."
  [m]
  (outlook/record m))

(defn risks
  "The outlook's `n` likeliest escalations in `channel` (default violence),
  by calibrated probability."
  [outlook & {:keys [channel n] :or {channel :violence n 20}}]
  (outlook/risks outlook :channel channel :n n))

(defn connections
  "What drives node `id`'s activity in `channel`: the strongest sources and
  the share of its typical rate each accounts for."
  [m id channel & {:keys [n] :or {n 10}}]
  (outlook/connections m id channel :n n))

(defn load
  "The model kept in `store` (a bnm.store/ModelStore), or nil when it is
  empty. Buffered events come back with it; a legacy bnm snapshot is
  translated transparently and rewritten compat on first save!."
  [store]
  (store/load store))

(defn save!
  "Saves `m` to `store` and returns it marked saved, writing only what
  changed (see bnm-compat.store/save!)."
  [store m]
  (store/save! store m))

(defn drivers
  "What drives node `id`'s activity in `channel`, read from `store` without
  loading the model."
  [store id channel & {:keys [n] :or {n 10}}]
  (store/drivers store id channel :n n))
