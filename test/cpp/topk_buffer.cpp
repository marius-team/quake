// topk_buffer_test.cpp

#include <gtest/gtest.h>
#include <torch/torch.h>
#include <memory>
#include <vector>
#include <limits>

#include "list_scanning.h"

// Test fixture for TypedTopKBuffer
class TypedTopKBufferTest : public ::testing::Test {
protected:
    // Helper function to create a TopkBuffer
    std::shared_ptr<TopkBuffer> create_buffer(int k, bool is_descending) {
        return std::make_shared<TypedTopKBuffer<float, int64_t>>(k, is_descending, k* 100, 0);
    }
};

// Test adding individual elements and verifying top-k for L2
TEST_F(TypedTopKBufferTest, AddElements_L2) {
    int k = 3;
    bool is_descending = false; // L2: smaller distances are better
    auto buffer = create_buffer(k, is_descending);

    // Add distances
    buffer->add(5.0, 1);
    buffer->add(3.0, 2);
    buffer->add(4.0, 3);
    buffer->add(2.0, 4); // This should replace 5.0

    // Expected top-k: 2.0, 3.0, 4.0
    std::vector<float> expected_dists = {2.0, 3.0, 4.0};
    std::vector<int64_t> expected_ids = {4, 2, 3};

    auto topk_dists = buffer->get_topk();
    auto topk_ids = buffer->get_topk_indices();

    ASSERT_EQ(topk_dists.size(), expected_dists.size());
    ASSERT_EQ(topk_ids.size(), expected_ids.size());

    for (int i = 0; i < k; i++) {
        EXPECT_FLOAT_EQ(topk_dists[i], expected_dists[i]);
        EXPECT_EQ(topk_ids[i], expected_ids[i]);
    }
}

// Test adding individual elements and verifying top-k for Inner Product
TEST_F(TypedTopKBufferTest, AddElements_InnerProduct) {
    int k = 3;
    bool is_descending = true; // Inner Product: larger scores are better
    auto buffer = create_buffer(k, is_descending);

    // Add distances (similar to inner product scores)
    buffer->add(0.5, 1);
    buffer->add(0.3, 2);
    buffer->add(0.4, 3);
    buffer->add(0.6, 4); // This should replace 0.3

    // Expected top-k: 0.6, 0.5, 0.4
    std::vector<float> expected_dists = {0.6, 0.5, 0.4};
    std::vector<int64_t> expected_ids = {4, 1, 3};

    auto topk_dists = buffer->get_topk();
    auto topk_ids = buffer->get_topk_indices();

    ASSERT_EQ(topk_dists.size(), expected_dists.size());
    ASSERT_EQ(topk_ids.size(), expected_ids.size());

    for (int i = 0; i < k; i++) {
        EXPECT_FLOAT_EQ(topk_dists[i], expected_dists[i]);
        EXPECT_EQ(topk_ids[i], expected_ids[i]);
    }
}

// Test batch adding elements for L2
TEST_F(TypedTopKBufferTest, BatchAddElements_L2) {
    int k = 2;
    bool is_descending = false; // L2
    auto buffer = create_buffer(k, is_descending);

    // Batch add: distances and ids
    std::vector<float> distances = {1.0, 4.0, 2.0};
    std::vector<int64_t> ids = {10, 20, 30};
    buffer->batch_add(distances.data(), ids.data(), distances.size());

    // Expected top-k: 1.0, 2.0
    std::vector<float> expected_dists = {1.0, 2.0};
    std::vector<int64_t> expected_ids = {10, 30};

    auto topk_dists = buffer->get_topk();
    auto topk_ids = buffer->get_topk_indices();

    ASSERT_EQ(topk_dists.size(), expected_dists.size());
    ASSERT_EQ(topk_ids.size(), expected_ids.size());

    for (int i = 0; i < k; i++) {
        EXPECT_FLOAT_EQ(topk_dists[i], expected_dists[i]);
        EXPECT_EQ(topk_ids[i], expected_ids[i]);
    }
}

// Test batch adding elements for Inner Product
TEST_F(TypedTopKBufferTest, BatchAddElements_InnerProduct) {
    int k = 2;
    bool is_descending = true; // Inner Product
    auto buffer = create_buffer(k, is_descending);

    // Batch add: inner product scores and ids
    std::vector<float> scores = {0.1, 0.4, 0.3};
    std::vector<int64_t> ids = {100, 200, 300};
    buffer->batch_add(scores.data(), ids.data(), scores.size());

    // Expected top-k: 0.4, 0.3
    std::vector<float> expected_dists = {0.4, 0.3};
    std::vector<int64_t> expected_ids = {200, 300};

    auto topk_dists = buffer->get_topk();
    auto topk_ids = buffer->get_topk_indices();

    ASSERT_EQ(topk_dists.size(), expected_dists.size());
    ASSERT_EQ(topk_ids.size(), expected_ids.size());

    for (int i = 0; i < k; i++) {
        EXPECT_FLOAT_EQ(topk_dists[i], expected_dists[i]);
        EXPECT_EQ(topk_ids[i], expected_ids[i]);
    }
}

// Test flushing the buffer
TEST_F(TypedTopKBufferTest, FlushBuffer) {
    int k = 2;
    bool is_descending = false; // L2
    auto buffer = create_buffer(k, is_descending);

    // Add more elements than capacity to force flushing
    std::vector<float> distances = {5.0, 1.0, 3.0, 2.0, 4.0};
    std::vector<int64_t> ids = {50, 10, 30, 20, 40};
    for (size_t i = 0; i < distances.size(); i++) {
        buffer->add(distances[i], ids[i]);
    }

    // Expected top-k: 1.0, 2.0
    std::vector<float> expected_dists = {1.0f, 2.0f};
    std::vector<int64_t> expected_ids = {10, 20};

    auto topk_dists = buffer->get_topk();
    auto topk_ids = buffer->get_topk_indices();

    ASSERT_EQ(topk_dists.size(), expected_dists.size());
    ASSERT_EQ(topk_ids.size(), expected_ids.size());

    for (int i = 0; i < k; i++) {
        EXPECT_FLOAT_EQ(topk_dists[i], expected_dists[i]);
        EXPECT_EQ(topk_ids[i], expected_ids[i]);
    }
}

// Test buffer with less than k elements
TEST_F(TypedTopKBufferTest, LessThanKElements) {
    int k = 3;
    bool is_descending = false; // L2
    auto buffer = create_buffer(k, is_descending);

    // Add only two elements
    buffer->add(2.0, 20);
    buffer->add(1.0, 10);

    // Expected top-k: 1.0, 2.0, +infinity
    std::vector<float> expected_dists = {1.0f, 2.0f, std::numeric_limits<float>::infinity()};
    std::vector<int64_t> expected_ids = {10, 20, -1};

    auto topk_dists = buffer->get_topk();
    auto topk_ids = buffer->get_topk_indices();



    ASSERT_EQ(topk_dists.size(), 2);
    ASSERT_EQ(topk_ids.size(), 2);

    for (int i = 0; i < 2; i++) {
        std::cout << "i: " << i << " topk_dists[i]: " << topk_dists[i] << " expected_dists[i]: " << expected_dists[i] << std::endl;
        EXPECT_FLOAT_EQ(topk_dists[i], expected_dists[i]);
        EXPECT_EQ(topk_ids[i], expected_ids[i]);
    }
}

// Test TopkBuffer reset
TEST_F(TypedTopKBufferTest, ResetBuffer) {
    int k = 2;
    bool is_descending = false; // L2
    auto buffer = create_buffer(k, is_descending);

    // Add some elements
    buffer->add(3.0, 30);
    buffer->add(1.0, 10);
    buffer->add(2.0, 20);

    // Reset the buffer
    buffer->reset();

    // After reset, topk should be initialized to +infinity for L2
    std::vector<float> expected_dists = {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::infinity()};
    std::vector<int64_t> expected_ids = {-1, -1};

    auto topk_dists = buffer->get_topk();
    auto topk_ids = buffer->get_topk_indices();

    ASSERT_EQ(topk_dists.size(), 0);
    ASSERT_EQ(topk_ids.size(), 0);
}

// Test that TopkBuffer maintains correct order for L2
TEST_F(TypedTopKBufferTest, Order_L2) {
    int k = 3;
    bool is_descending = false; // L2
    auto buffer = create_buffer(k, is_descending);

    // Add unsorted distances
    buffer->add(4.0, 40);
    buffer->add(1.0, 10);
    buffer->add(3.0, 30);
    buffer->add(2.0, 20);
    buffer->add(5.0, 50);

    // Expected top-k: 1.0, 2.0, 3.0
    std::vector<float> expected_dists = {1.0, 2.0, 3.0};
    std::vector<int64_t> expected_ids = {10, 20, 30};

    auto topk_dists = buffer->get_topk();
    auto topk_ids = buffer->get_topk_indices();

    ASSERT_EQ(topk_dists.size(), expected_dists.size());
    ASSERT_EQ(topk_ids.size(), expected_ids.size());

    for (int i = 0; i < k; i++) {
        EXPECT_FLOAT_EQ(topk_dists[i], expected_dists[i]);
        EXPECT_EQ(topk_ids[i], expected_ids[i]);
    }
}

// Test that TopkBuffer maintains correct order for Inner Product
TEST_F(TypedTopKBufferTest, Order_InnerProduct) {
    int k = 2;
    bool is_descending = true; // Inner Product
    auto buffer = create_buffer(k, is_descending);

    // Add unsorted inner product scores
    buffer->add(0.2, 200);
    buffer->add(0.5, 500);
    buffer->add(0.3, 300);
    buffer->add(0.6, 600);

    // Expected top-k: 0.6, 0.5
    std::vector<float> expected_dists = {0.6, 0.5};
    std::vector<int64_t> expected_ids = {600, 500};

    auto topk_dists = buffer->get_topk();
    auto topk_ids = buffer->get_topk_indices();

    ASSERT_EQ(topk_dists.size(), expected_dists.size());
    ASSERT_EQ(topk_ids.size(), expected_ids.size());

    for (int i = 0; i < k; i++) {
        EXPECT_FLOAT_EQ(topk_dists[i], expected_dists[i]);
        EXPECT_EQ(topk_ids[i], expected_ids[i]);
    }
}

// Fast k == 1 selection path (L2 and Inner Product, including overflow flushes)
TEST_F(TypedTopKBufferTest, Top1FastPath_L2AndInnerProduct) {
    TopkBuffer l2_buf(1, false, 4, 0);
    std::vector<float> vals = {5.0f, 3.0f, 9.0f, 1.5f, 4.0f, 0.25f, 2.0f};
    std::vector<int64_t> ids = {10, 20, 30, 40, 50, 60, 70};
    for (size_t i = 0; i < vals.size(); ++i) {
        l2_buf.add(vals[i], ids[i]);
    }
    auto d_l2 = l2_buf.get_topk();
    auto i_l2 = l2_buf.get_topk_indices();
    ASSERT_EQ(d_l2.size(), 1u);
    ASSERT_EQ(i_l2.size(), 1u);
    EXPECT_FLOAT_EQ(d_l2[0], 0.25f);
    EXPECT_EQ(i_l2[0], 60);

    TopkBuffer ip_buf(1, true, 4, 0);
    for (size_t i = 0; i < vals.size(); ++i) {
        ip_buf.add(vals[i], ids[i]);
    }
    auto d_ip = ip_buf.get_topk();
    auto i_ip = ip_buf.get_topk_indices();
    ASSERT_EQ(d_ip.size(), 1u);
    ASSERT_EQ(i_ip.size(), 1u);
    EXPECT_FLOAT_EQ(d_ip[0], 9.0f);
    EXPECT_EQ(i_ip[0], 30);
}

// Verify sorted_ tracking stays valid across consecutive reads and resets on add/batch_add
TEST_F(TypedTopKBufferTest, SortedStateInvalidationAndLargeKFallback) {
    // When head_ < k, adding an out-of-order element after flush must invalidate sorted_
    {
        TopkBuffer small_buf(10, false, 100, 0);
        small_buf.add(5.0f, 50);
        small_buf.add(2.0f, 20);
        auto d0 = small_buf.get_topk();
        ASSERT_EQ(d0.size(), 2u);
        EXPECT_FLOAT_EQ(d0[0], 2.0f);
        EXPECT_FLOAT_EQ(d0[1], 5.0f);

        small_buf.add(1.0f, 10);  // head_ = 3 <= k = 10
        auto d1 = small_buf.get_topk();
        auto i1 = small_buf.get_topk_indices();
        ASSERT_EQ(d1.size(), 3u);
        EXPECT_FLOAT_EQ(d1[0], 1.0f);
        EXPECT_EQ(i1[0], 10);
        EXPECT_FLOAT_EQ(d1[1], 2.0f);
        EXPECT_FLOAT_EQ(d1[2], 5.0f);
    }

    // k = 10 exercises pdqpartial_sort_branchless and sorted_ fast path
    TopkBuffer buf(10, false, 100, 0);
    for (int i = 20; i >= 1; --i) {
        buf.add(static_cast<float>(i), i * 10);
    }
    auto d1 = buf.get_topk();
    auto i1 = buf.get_topk_indices();
    ASSERT_EQ(d1.size(), 10u);
    EXPECT_FLOAT_EQ(d1[0], 1.0f);
    EXPECT_EQ(i1[0], 10);
    EXPECT_FLOAT_EQ(d1[9], 10.0f);

    // Adding a strictly better element after flush must invalidate sorted_
    buf.add(0.5f, 999);
    auto d2 = buf.get_topk();
    auto i2 = buf.get_topk_indices();
    ASSERT_EQ(d2.size(), 10u);
    EXPECT_FLOAT_EQ(d2[0], 0.5f);
    EXPECT_EQ(i2[0], 999);
    EXPECT_FLOAT_EQ(d2[9], 9.0f);

    // Adding via batch_add across capacity must invalidate sorted_ and copy cleanly
    std::vector<float> extra_d = {0.25f, 50.0f, 0.125f};
    std::vector<int64_t> extra_i = {1001, 1002, 1003};
    buf.batch_add(extra_d.data(), extra_i.data(), static_cast<int>(extra_d.size()));
    auto d3 = buf.get_topk();
    auto i3 = buf.get_topk_indices();
    EXPECT_FLOAT_EQ(d3[0], 0.125f);
    EXPECT_EQ(i3[0], 1003);
    EXPECT_FLOAT_EQ(d3[1], 0.25f);
    EXPECT_EQ(i3[1], 1001);

    // k = 300 exercises the heap fallback path (m > kStackScratch = 256)
    TopkBuffer large_buf(300, false, 600, 0);
    for (int i = 0; i < 450; ++i) {
        large_buf.add(static_cast<float>(450 - i), static_cast<int64_t>(i));
    }
    auto dl = large_buf.get_topk();
    auto il = large_buf.get_topk_indices();
    ASSERT_EQ(dl.size(), 300u);
    ASSERT_EQ(il.size(), 300u);
    EXPECT_FLOAT_EQ(dl[0], 1.0f);
    EXPECT_EQ(il[0], 449);
    EXPECT_FLOAT_EQ(dl[299], 300.0f);
    EXPECT_EQ(il[299], 150);
}

// Verify scan_list L2 squared-pivot pre-filtering preserves exact IEEE-754 boundary behavior
TEST_F(TypedTopKBufferTest, ScanListL2PivotIEEE754Boundaries) {
    const float q[1] = {0.0f};
    const int64_t ids[3] = {101, 102, 103};

    // 1) Non-positive and NaN pivots accept nothing
    {
        const float vecs[3] = {0.0f, 1.0f, 2.0f};
        for (float bad_pivot : {0.0f, -1.0f, -std::numeric_limits<float>::infinity(),
                                std::numeric_limits<float>::quiet_NaN()}) {
            TopkBuffer buf(10, false, 100, 0);
            scan_list_with_ids_l2(q, vecs, ids, 3, 1, buf, bad_pivot);
            EXPECT_EQ(buf.get_topk().size(), 0u);
            TopkBuffer buf_noids(10, false, 100, 0);
            scan_list_no_ids_l2(q, vecs, 3, 1, buf_noids, bad_pivot);
            EXPECT_EQ(buf_noids.get_topk().size(), 0u);
        }
    }

    // 2) Huge finite pivot where float(pivot)*float(pivot) overflows to +inf,
    //    while double(pivot)*double(pivot) stays exact and finite.
    {
        const float pivot = 1.0e20f;
        const float vecs[3] = {0.0f, 5.0e19f, 1.0e19f};
        TopkBuffer buf(10, false, 100, 0);
        scan_list_with_ids_l2(q, vecs, ids, 3, 1, buf, pivot);
        auto d = buf.get_topk();
        auto r = buf.get_topk_indices();
        ASSERT_EQ(d.size(), 2u);
        EXPECT_EQ(r[0], 101);
        EXPECT_EQ(r[1], 103);
    }

    // 3) Tiny pivot where float(pivot)*float(pivot) underflows to 0.0f,
    //    while double(pivot)*double(pivot) stays exact and positive.
    {
        const float pivot = 1.0e-23f;  // float(pivot)*float(pivot) == 0.0f
        const float vecs[2] = {0.0f, 1.0f};
        const int64_t ids2[2] = {201, 202};
        TopkBuffer buf2(10, false, 100, 0);
        scan_list_with_ids_l2(q, vecs, ids2, 2, 1, buf2, pivot);
        auto d2 = buf2.get_topk();
        auto r2 = buf2.get_topk_indices();
        ASSERT_EQ(d2.size(), 1u);
        EXPECT_EQ(r2[0], 201);
        EXPECT_FLOAT_EQ(d2[0], 0.0f);
    }

    // 4) Exact rounding boundary: pivot = 1 + 2^-23, v = (1, 2^-11) gives exact
    //    d2 = 1 + 2^-22 < double(pivot)^2 = 1 + 2^-22 + 2^-46, yet sqrtf(d2) rounds up
    //    to pivot, so the inner `dist < pivot` check must still reject it.
    {
        const float pivot = 1.0f + std::ldexp(1.0f, -23);
        const float q2[2] = {0.0f, 0.0f};
        const float v2[6] = {1.0f, std::ldexp(1.0f, -11), pivot, 0.0f, 0.5f, 0.5f};
        const int64_t ids2[3] = {301, 302, 303};

        TopkBuffer buf(10, false, 100, 0);
        scan_list_with_ids_l2(q2, v2, ids2, 3, 2, buf, pivot);
        auto got_ids = buf.get_topk_indices();
        ASSERT_EQ(got_ids.size(), 1u);
        EXPECT_EQ(got_ids[0], 303);
    }

    // 5) +inf pivot accepts all finite vectors (both with and without IDs)
    {
        const float vecs[3] = {1.0f, 2.0f, 3.0f};
        TopkBuffer buf(10, false, 100, 0);
        scan_list_with_ids_l2(q, vecs, ids, 3, 1, buf, std::numeric_limits<float>::infinity());
        ASSERT_EQ(buf.get_topk().size(), 3u);
        TopkBuffer buf_noids(10, false, 100, 0);
        scan_list_no_ids_l2(q, vecs, 3, 1, buf_noids, std::numeric_limits<float>::infinity());
        ASSERT_EQ(buf_noids.get_topk().size(), 3u);
    }
}
