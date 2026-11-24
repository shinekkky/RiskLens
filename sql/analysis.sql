CREATE TABLE orders(
    order_id VARCHAR(20),
    user_id VARCHAR(20),
    merchant_id VARCHAR(20),
    city VARCHAR(50),
    category VARCHAR(50),
    order_time DATETIME,
    order_amount DECIMAL(10, 2),
    is_new_user INT,
    status VARCHAR(20)
)
