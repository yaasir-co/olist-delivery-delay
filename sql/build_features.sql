WITH geo_agg AS (
    -- Geolocation has multiple coordinates per zip prefix; average them first
    SELECT
        CAST(geolocation_zip_code_prefix AS VARCHAR) AS zip_prefix,
        AVG(geolocation_lat) AS lat,
        AVG(geolocation_lng) AS lng
    FROM read_csv_auto('data/raw/olist_geolocation_dataset.csv', header = TRUE)
    GROUP BY 1
),

items_enriched AS (
    SELECT
        oi.order_id,
        COUNT(*) AS total_items,
        COUNT(DISTINCT oi.product_id) AS unique_products,
        COUNT(DISTINCT oi.seller_id) AS unique_sellers,
        SUM(oi.price) AS total_price,
        SUM(oi.freight_value) AS total_freight,
        SUM(oi.freight_value) / NULLIF(SUM(oi.price), 0) AS freight_to_price_ratio,
        MIN(TRY_CAST(oi.shipping_limit_date AS TIMESTAMP)) AS min_shipping_limit_ts,
        SUM(COALESCE(p.product_weight_g, 0)) AS total_weight_g,
        MAX(COALESCE(p.product_weight_g, 0)) AS max_item_weight_g,
        SUM(
            COALESCE(p.product_length_cm, 0) *
            COALESCE(p.product_height_cm, 0) *
            COALESCE(p.product_width_cm, 0)
        ) AS total_volume_cm3,
        AVG(COALESCE(p.product_photos_qty, 0)) AS avg_product_photos,
        -- Primary category, seller, and seller state anchored to highest-priced item
        ARG_MAX(
            COALESCE(pt.product_category_name_english, p.product_category_name, 'unknown'),
            oi.price
        ) AS primary_category_en,
        ARG_MAX(oi.seller_id, oi.price) AS primary_seller_id,
        ARG_MAX(s.seller_state, oi.price) AS primary_seller_state,
        ARG_MAX(CAST(s.seller_zip_code_prefix AS VARCHAR), oi.price) AS primary_seller_zip
    FROM read_csv_auto('data/raw/olist_order_items_dataset.csv', header = TRUE) oi
    LEFT JOIN read_csv_auto('data/raw/olist_products_dataset.csv', header = TRUE) p
        ON oi.product_id = p.product_id
    LEFT JOIN read_csv_auto('data/raw/product_category_name_translation.csv', header = TRUE) pt
        ON p.product_category_name = pt.product_category_name
    LEFT JOIN read_csv_auto('data/raw/olist_sellers_dataset.csv', header = TRUE) s
        ON oi.seller_id = s.seller_id
    GROUP BY oi.order_id
),

payments_agg AS (
    SELECT
        order_id,
        COUNT(*) AS payment_count,
        MAX(payment_installments) AS max_installments,
        SUM(payment_value) AS total_payment_value,
        ARG_MAX(payment_type, payment_value) AS primary_payment_type
    FROM read_csv_auto('data/raw/olist_order_payments_dataset.csv', header = TRUE)
    GROUP BY order_id
),

reviews_eda AS (
    -- Post-delivery metric: strictly excluded from model features to prevent leakage
    SELECT
        order_id,
        AVG(review_score) AS eda_avg_review_score
    FROM read_csv_auto('data/raw/olist_order_reviews_dataset.csv', header = TRUE)
    GROUP BY order_id
),

base_orders AS (
    SELECT
        o.order_id,
        o.customer_id,
        TRY_CAST(o.order_purchase_timestamp AS TIMESTAMP) AS purchase_ts,
        TRY_CAST(o.order_approved_at AS TIMESTAMP) AS approved_ts,
        TRY_CAST(o.order_delivered_customer_date AS TIMESTAMP) AS delivered_customer_ts,
        TRY_CAST(o.order_estimated_delivery_date AS TIMESTAMP) AS estimated_delivery_ts,
        c.customer_state,
        CAST(c.customer_zip_code_prefix AS VARCHAR) AS customer_zip
    FROM read_csv_auto('data/raw/olist_orders_dataset.csv', header = TRUE) o
    INNER JOIN read_csv_auto('data/raw/olist_customers_dataset.csv', header = TRUE) c
        ON o.customer_id = c.customer_id
    WHERE o.order_status = 'delivered'
      AND TRY_CAST(o.order_delivered_customer_date AS TIMESTAMP) IS NOT NULL
      AND TRY_CAST(o.order_estimated_delivery_date AS TIMESTAMP) IS NOT NULL
      AND TRY_CAST(o.order_purchase_timestamp AS TIMESTAMP) IS NOT NULL
)

SELECT
    b.order_id,
    b.purchase_ts,

    -- Target variables
    CASE
        WHEN b.delivered_customer_ts > b.estimated_delivery_ts THEN 1
        ELSE 0
    END AS is_delayed,
    DATE_DIFF('hour', b.estimated_delivery_ts, b.delivered_customer_ts) / 24.0 AS eda_delay_days,
    r.eda_avg_review_score,

    -- Promised delivery & approval window features (known at dispatch commitment)
    DATE_DIFF('minute', b.purchase_ts, b.estimated_delivery_ts) / 1440.0 AS promised_delivery_days,
    COALESCE(DATE_DIFF('minute', b.purchase_ts, b.approved_ts) / 60.0, 0.0) AS approval_lag_hours,
    DATE_DIFF('minute', b.purchase_ts, ie.min_shipping_limit_ts) / 1440.0 AS shipping_limit_days,

    -- Basket & physical product features
    ie.total_items,
    ie.unique_products,
    ie.unique_sellers,
    ie.total_price,
    ie.total_freight,
    COALESCE(ie.freight_to_price_ratio, 0.0) AS freight_to_price_ratio,
    ie.total_weight_g,
    ie.max_item_weight_g,
    ie.total_volume_cm3,
    ie.avg_product_photos,
    ie.primary_category_en,
    ie.primary_seller_id,

    -- Geospatial & route features
    b.customer_state,
    ie.primary_seller_state,
    CASE WHEN b.customer_state <> ie.primary_seller_state THEN 1 ELSE 0 END AS is_interstate,
    CASE
        WHEN c_geo.lat IS NOT NULL AND s_geo.lat IS NOT NULL THEN
            2 * 6371.0 * ASIN(SQRT(LEAST(1.0,
                POWER(SIN(RADIANS(c_geo.lat - s_geo.lat) / 2.0), 2) +
                COS(RADIANS(s_geo.lat)) * COS(RADIANS(c_geo.lat)) *
                POWER(SIN(RADIANS(c_geo.lng - s_geo.lng) / 2.0), 2)
            )))
        ELSE NULL
    END AS haversine_km,

    -- Payment features
    COALESCE(pa.payment_count, 1) AS payment_count,
    COALESCE(pa.max_installments, 1) AS max_installments,
    COALESCE(pa.total_payment_value, ie.total_price + ie.total_freight) AS total_payment_value,
    COALESCE(pa.primary_payment_type, 'unknown') AS primary_payment_type,

    -- Seasonality features
    EXTRACT(MONTH FROM b.purchase_ts) AS purchase_month,
    EXTRACT(DOW FROM b.purchase_ts) AS purchase_dayofweek,
    EXTRACT(HOUR FROM b.purchase_ts) AS purchase_hour,
    CASE
        WHEN EXTRACT(MONTH FROM b.purchase_ts) = 11
         AND EXTRACT(DAY FROM b.purchase_ts) BETWEEN 20 AND 30 THEN 1
        ELSE 0
    END AS is_black_friday_week

FROM base_orders b
INNER JOIN items_enriched ie ON b.order_id = ie.order_id
LEFT JOIN payments_agg pa ON b.order_id = pa.order_id
LEFT JOIN reviews_eda r ON b.order_id = r.order_id
LEFT JOIN geo_agg c_geo ON b.customer_zip = c_geo.zip_prefix
LEFT JOIN geo_agg s_geo ON ie.primary_seller_zip = s_geo.zip_prefix
ORDER BY b.purchase_ts ASC;