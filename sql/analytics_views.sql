-- Order-level warehouse. Repeat outcomes use all placed orders, including orders
-- that were not ultimately delivered; delivery features use the first delivered
-- order and aggregate item/seller attributes instead of arbitrary minimum IDs.

CREATE OR REPLACE VIEW v_order_enriched AS
WITH item_detail AS (
    SELECT
        i.order_id, i.seller_id, i.product_id, i.price, i.freight_value,
        s.seller_state, s.seller_zip_code_prefix,
        p.product_category_name, p.product_weight_g, c.customer_state
    FROM raw_order_items i
    LEFT JOIN raw_sellers s USING (seller_id)
    LEFT JOIN raw_products p USING (product_id)
    JOIN raw_orders o USING (order_id)
    JOIN raw_customers c USING (customer_id)
), item_agg AS (
    SELECT
        order_id,
        COUNT(*) AS n_items,
        COUNT(DISTINCT seller_id) AS n_sellers,
        COUNT(DISTINCT product_category_name) AS n_categories,
        SUM(price) AS items_price_brl,
        SUM(freight_value) AS total_freight_brl,
        SUM(product_weight_g) AS product_weight_g,
        MAX(CASE WHEN seller_state IS NOT NULL AND seller_state <> customer_state THEN 1 ELSE 0 END) AS is_interstate,
        CASE WHEN COUNT(DISTINCT seller_state) = 1 THEN MIN(seller_state) ELSE 'multiple' END AS seller_state,
        CASE WHEN COUNT(DISTINCT seller_id) = 1 THEN MIN(seller_zip_code_prefix) ELSE NULL END AS seller_zip_code_prefix,
        CASE WHEN COUNT(DISTINCT product_category_name) = 1
             THEN MIN(product_category_name) ELSE 'multiple_categories' END AS product_category_name
    FROM item_detail
    GROUP BY order_id
), payment_agg AS (
    SELECT order_id, SUM(payment_value) AS total_payment_brl,
           MAX(payment_installments) AS max_installments,
           FIRST(payment_type ORDER BY payment_value DESC) AS primary_payment_type
    FROM raw_order_payments GROUP BY order_id
), review_agg AS (
    SELECT order_id, AVG(review_score) AS review_score,
           STRING_AGG(COALESCE(review_comment_title, '') || ' ' || COALESCE(review_comment_message, ''), ' | ') AS review_text,
           MAX(CASE WHEN LENGTH(TRIM(COALESCE(review_comment_title, '') || COALESCE(review_comment_message, ''))) > 0 THEN 1 ELSE 0 END) AS has_review_text
    FROM raw_order_reviews GROUP BY order_id
), geo_centroids AS (
    SELECT geolocation_zip_code_prefix AS zip_prefix,
           AVG(geolocation_lat) AS lat, AVG(geolocation_lng) AS lng
    FROM raw_geolocation GROUP BY geolocation_zip_code_prefix
)
SELECT
    o.order_id, c.customer_unique_id, c.customer_zip_code_prefix, c.customer_city, c.customer_state,
    o.order_status,
    CAST(o.order_purchase_timestamp AS TIMESTAMP) AS order_purchase_ts,
    CAST(o.order_approved_at AS TIMESTAMP) AS order_approved_ts,
    CAST(o.order_delivered_carrier_date AS TIMESTAMP) AS order_carrier_ts,
    CAST(o.order_delivered_customer_date AS TIMESTAMP) AS order_delivered_ts,
    CAST(o.order_estimated_delivery_date AS TIMESTAMP) AS order_estimated_ts,
    ia.n_items, ia.n_sellers, ia.n_categories, ia.items_price_brl, ia.total_freight_brl,
    pa.total_payment_brl, pa.max_installments, pa.primary_payment_type,
    ra.review_score, ra.review_text, COALESCE(ra.has_review_text, 0) AS has_review_text,
    ia.seller_state, ia.seller_zip_code_prefix, ia.is_interstate,
    COALESCE(ct.product_category_name_english, ia.product_category_name, 'unknown') AS product_category_en,
    ia.product_weight_g, cg.lat AS customer_lat, cg.lng AS customer_lng,
    sg.lat AS seller_lat, sg.lng AS seller_lng
FROM raw_orders o
JOIN raw_customers c USING (customer_id)
LEFT JOIN item_agg ia USING (order_id)
LEFT JOIN payment_agg pa USING (order_id)
LEFT JOIN review_agg ra USING (order_id)
LEFT JOIN raw_category_translation ct ON ia.product_category_name = ct.product_category_name
LEFT JOIN geo_centroids cg ON c.customer_zip_code_prefix = cg.zip_prefix
LEFT JOIN geo_centroids sg ON CAST(ia.seller_zip_code_prefix AS INTEGER) = sg.zip_prefix;

CREATE OR REPLACE VIEW v_customer_cohort AS
WITH all_orders AS (
    SELECT e.* FROM v_order_enriched e
    WHERE e.order_purchase_ts IS NOT NULL
), first_delivered AS (
    SELECT *, ROW_NUMBER() OVER (
        PARTITION BY customer_unique_id ORDER BY order_purchase_ts, order_id
    ) AS delivered_seq
    FROM all_orders
    WHERE order_status = 'delivered'
      AND order_delivered_ts IS NOT NULL
      AND order_estimated_ts IS NOT NULL
), horizon AS (
    -- Right-censor at the latest observed purchase timestamp in the full order table.
    SELECT MAX(CAST(order_purchase_timestamp AS TIMESTAMP)) AS max_purchase_ts FROM raw_orders
), outcomes AS (
    SELECT
        f.*,
        h.max_purchase_ts,
        MIN(CASE WHEN a.order_purchase_ts > f.order_purchase_ts
                      AND a.order_purchase_ts <= h.max_purchase_ts
                      AND a.order_purchase_ts <= f.order_delivered_ts
                 THEN a.order_purchase_ts END) AS first_predelivery_repeat_ts,
        MIN(CASE WHEN a.order_purchase_ts > f.order_delivered_ts
                      AND a.order_purchase_ts <= h.max_purchase_ts
                 THEN a.order_purchase_ts END) AS next_postdelivery_purchase_ts
    FROM first_delivered f
    CROSS JOIN horizon h
    LEFT JOIN all_orders a ON a.customer_unique_id = f.customer_unique_id
    WHERE f.delivered_seq = 1
    GROUP BY ALL
)
SELECT
    *,
    EXTRACT(EPOCH FROM (order_delivered_ts - order_estimated_ts)) / 86400.0 AS delay_days,
    EXTRACT(EPOCH FROM (order_carrier_ts - COALESCE(order_approved_ts, order_purchase_ts))) / 86400.0 AS seller_dispatch_days,
    EXTRACT(EPOCH FROM (order_delivered_ts - order_carrier_ts)) / 86400.0 AS carrier_transit_days,
    EXTRACT(EPOCH FROM (order_delivered_ts - order_purchase_ts)) / 86400.0 AS total_fulfillment_days,
    EXTRACT(EPOCH FROM (order_estimated_ts - order_purchase_ts)) / 86400.0 AS promised_lead_days,
    CASE WHEN next_postdelivery_purchase_ts IS NOT NULL OR first_predelivery_repeat_ts IS NOT NULL THEN 1 ELSE 0 END AS event_repurchase,
    CASE WHEN first_predelivery_repeat_ts IS NOT NULL THEN 1 ELSE 0 END AS had_predeliv_repeat,
    CASE WHEN next_postdelivery_purchase_ts IS NOT NULL THEN 1 ELSE 0 END AS event_post_repurchase,
    CASE
        WHEN next_postdelivery_purchase_ts IS NOT NULL
        THEN GREATEST(0.5, EXTRACT(EPOCH FROM (next_postdelivery_purchase_ts - order_delivered_ts)) / 86400.0)
        ELSE GREATEST(0.5, EXTRACT(EPOCH FROM (max_purchase_ts - order_delivered_ts)) / 86400.0)
    END AS post_survival_days,
    EXTRACT(EPOCH FROM (max_purchase_ts - order_delivered_ts)) / 86400.0 AS followup_available_days
FROM outcomes;
