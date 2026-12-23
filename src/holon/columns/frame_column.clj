(ns holon.columns.frame-column
  "A reference frame that knows which things it can hold, and where on each
  thing its features are.

  Joins a location column (features at places) with a column pooler (cells
  that name a thing). The cells of the parent frame are a lateral input of
  the pooler. A parent therefore predicts which things may be found in it,
  and only their places are considered when a feature is sensed. Without
  that, a feature found in many places would activate all of them.

  A place is stored as part of its thing, and the thing as part of its
  parents. A thing found in another parent keeps everything known about it."
  (:require [holon.columns.column-pooler :as cp]
            [holon.columns.location-column :as lc]))

(defn make-frame-column
  "`:location` holds options for `location-column/make-column`, `:things`
  those for `column-pooler/make-pooler`. `:parent-cells` is the size of the
  layer that names the parent frame."
  [{:keys [location things parent-cells seed] :or {parent-cells 4096 seed 42}}]
  (let [cell-count (:cell-count things (:cell-count cp/default-params))
        column (lc/make-column (merge {:seed seed} location {:thing-cells cell-count}))
        {:keys [column-count cells-per-column]} (:params (:features column))]
    {:column column
     :things (cp/make-pooler
              (-> (merge {:seed (inc (long seed))} things)
                  (assoc :input-width (* (long column-count) (long cells-per-column))
                         :lateral-widths [parent-cells])
                  ;; one place activates one cell per minicolumn, about ten
                  (update :proximal #(merge {:sample-size 10 :threshold 8} %))))}))

(defn reset
  "Forget what is sensed; what was learned stays."
  [fc]
  (-> fc (update :column lc/reset) (update :things cp/reset) (dissoc :out-of-place?)))

(defn start-thing
  "Begin a thing that is not known yet, at a random place of its own frame."
  [fc]
  {:column (lc/start-frame (:column fc))
   :things (cp/compute (cp/reset (:things fc)) {:input [] :learn? true})})

(defn move [fc displacement] (update fc :column lc/move displacement))

(defn thing-cells
  "Cells of everything this could be."
  [fc] (cp/active-cells (:things fc)))

(defn- candidates [fc parent]
  (let [active (thing-cells fc)]
    (if (seq active) active (cp/expected (:things fc) [parent]))))

(defn sense
  "Sense a feature here. `:parent` are the cells of the frame we are in, if
  known. When learning, the feature becomes part of the current thing, and the
  thing part of the parent.

  When nothing that was considered fits, this is not one of the usual things
  here (`:out-of-place?`). Then everything known is considered, whatever the
  parent, until the next `reset`."
  [{:keys [things out-of-place?] :as fc} minicolumns
   {:keys [parent learn?] :or {parent []}}]
  (let [usual (if (and out-of-place? (not learn?)) [] parent)
        column (lc/sense (:column fc) minicolumns learn? (candidates fc usual))
        misfit? (and (not learn?) (:misfit? column))
        ;; A new place makes all cells of the feature fire. The winners are the
        ;; ones that will stand for this place, so the thing is tied to those.
        ;; Tied to all, a second place with the same feature looks known.
        cells (if learn?
                (:winner-cells (:features column))
                (lc/feature-cells column))]
    (cond-> {:column column
             :things (cp/compute (if misfit? (cp/reset things) things)
                                 {:input (vec cells) :learn? learn?
                                  :lateral [(if misfit? [] usual)]})}
      (or out-of-place? misfit?) (assoc :out-of-place? true))))
