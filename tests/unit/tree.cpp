#include "adaptivespec/tree.hpp"
#include "../fake.hpp"
#include "adaptivespec/engine.hpp"
#include <gtest/gtest.h>
using namespace aspec;
TEST(Tree, TrieAndLongest) {
    Fake b;
    b.ingest(Tokens{4}, 0);
    Choices c{{{2, 9, 4}}, {{2, 3, 4}}, {{7, 8}}};
    TokenTree tree(1, 1, c);
    EXPECT_EQ(tree.rows[0].mask, 7u);
    EXPECT_EQ(tree.rows[1].mask, 3u);
    EXPECT_EQ(tree.rows.size(), 8u);
    EXPECT_EQ(tree.rows[2].pos, tree.rows[4].pos);
    auto p = evaluate_tree(b, tree);
    auto win = select_branch(b, c, tree, p, 4);
    EXPECT_EQ(win.branch, 1u);
    EXPECT_EQ(win.verdict.accepted, 3u);
    EXPECT_EQ(win.verdict.next, 1);
    keep_branch(b, 1);
    EXPECT_EQ(b.kv[0], (Tokens{4, 1, 2, 3, 4}));
    EXPECT_EQ(b.past(1), 0);
    EXPECT_THROW(select_branch(b, c, tree, {}, 1), std::invalid_argument);
    EXPECT_THROW(keep_branch(b, 1), std::invalid_argument);
    EXPECT_THROW(TokenTree(1, 0, {}), std::invalid_argument);
    EXPECT_THROW(TokenTree(1, 0, Choices(1)), std::invalid_argument);
    Fake tiny({8, 4, 1, 1});
    EXPECT_THROW(evaluate_tree(tiny, tree), std::length_error);
    b.fail_call = 3;
    EXPECT_THROW(evaluate_tree(b, TokenTree(1, b.past(), c)), std::runtime_error);
    EXPECT_EQ(b.past(0), 0);
}
TEST(Tree, RejectStaleOrMixedPaths) {
    Fake b;
    Choices c{{{2, 9}}, {{2, 3}}};
    TokenTree tree(1, 1, c);
    Tokens p{2, 3, 4, 4};
    auto edited = tree;
    edited.paths[0].back() = p.size();
    EXPECT_THROW(select_branch(b, c, edited, p, 3), std::invalid_argument);
    edited.paths[0].back() = tree.paths[1].back();
    EXPECT_THROW(select_branch(b, c, edited, p, 3), std::invalid_argument);
    edited.paths[0].clear();
    EXPECT_THROW(select_branch(b, c, edited, p, 3), std::invalid_argument);
    c[0].ids.back() = 3;
    EXPECT_THROW(select_branch(b, c, tree, p, 3), std::invalid_argument);
}
TEST(Tree, SpeculativeIntegration) {
    Fake b;
    Fixed f(3);
    b.predict = [](View) { return Token(50); };
    Request req{"1212341212561", 22};
    NGram n;
    auto r = speculative(b, req, n, f, {}, 4);
    EXPECT_EQ(r.ids, baseline(b, req).ids);
    EXPECT_GT(r.rounds.front().rows, 1 + r.rounds.front().proposed);
    EXPECT_THROW(speculative(b, req, n, f, {}, 17), std::invalid_argument);
}
