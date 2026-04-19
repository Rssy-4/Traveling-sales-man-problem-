#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <algorithm>
#include <random>
#include <chrono>
using namespace std;

const double INF = 1e18;

// ─────────────────────────────────────────────
//  POINT STRUCTURE
// ─────────────────────────────────────────────
struct Point {
    double x, y;
};

// Euclidean distance between two points
double dist(Point a, Point b) {
    return sqrt((a.x-b.x)*(a.x-b.x) + (a.y-b.y)*(a.y-b.y));
}

// Total length of a route
double routeLength(vector<int>& route, vector<Point>& pts) {
    double total = 0;
    for (int i = 1; i < route.size(); i++)
        total += dist(pts[route[i-1]], pts[route[i]]);
    return total;
}


// ─────────────────────────────────────────────
//  TIER 1 : K-Means++ Clustering
//  Groups all points into clusters of max 20 nodes
// ─────────────────────────────────────────────
vector<Point> kMeansPPSeed(vector<int>& group, vector<Point>& pts, int k) {
    mt19937 rng(42);
    vector<Point> centroids;

    // Pick first centroid randomly
    int first = group[rng() % group.size()];
    centroids.push_back(pts[first]);

    // Pick remaining centroids — farther points get higher probability
    while ((int)centroids.size() < k) {
        vector<double> weights(group.size());
        double total = 0;

        for (int i = 0; i < group.size(); i++) {
            double minD = INF;
            for (auto& c : centroids)
                minD = min(minD, dist(pts[group[i]], c));
            weights[i] = minD * minD;  // squared distance as weight
            total += weights[i];
        }

        // Pick next centroid based on weights
        uniform_real_distribution<double> pick(0, total);
        double mark = pick(rng);
        double running = 0;
        for (int i = 0; i < group.size(); i++) {
            running += weights[i];
            if (running >= mark) {
                centroids.push_back(pts[group[i]]);
                break;
            }
        }
    }
    return centroids;
}

vector<vector<int>> kMeansPartition(vector<int>& group, vector<Point>& pts, int k) {
    vector<Point> centroids = kMeansPPSeed(group, pts, k);
    vector<vector<int>> clusters(k);

    for (int iter = 0; iter < 30; iter++) {
        for (auto& c : clusters) c.clear();

        // Assign each point to nearest centroid
        for (int idx : group) {
            int best = 0;
            double bestD = INF;
            for (int c = 0; c < k; c++) {
                double d = dist(pts[idx], centroids[c]);
                if (d < bestD) { bestD = d; best = c; }
            }
            clusters[best].push_back(idx);
        }

        // Recalculate centroids
        bool changed = false;
        for (int c = 0; c < k; c++) {
            if (clusters[c].empty()) continue;
            double ax = 0, ay = 0;
            for (int idx : clusters[c]) { ax += pts[idx].x; ay += pts[idx].y; }
            Point newC = {ax/clusters[c].size(), ay/clusters[c].size()};
            if (dist(newC, centroids[c]) > 1e-6) changed = true;
            centroids[c] = newC;
        }
        if (!changed) break;
    }
    return clusters;
}

// Recursively split until every cluster is <= maxSize
void buildClusters(vector<int>& group, vector<Point>& pts, int maxSize, vector<vector<int>>& result) {
    if ((int)group.size() <= maxSize) {
        result.push_back(group);
        return;
    }
    int k = (group.size() + maxSize - 1) / maxSize;
    auto sub = kMeansPartition(group, pts, k);
    for (auto& s : sub) {
        if (!s.empty())
            buildClusters(s, pts, maxSize, result);
    }
}


// ─────────────────────────────────────────────
//  TIER 2 : Held-Karp Bitmask DP (Path-TSP)
//  Solves each cluster exactly
// ─────────────────────────────────────────────
vector<int> heldKarpPath(vector<int>& cluster, vector<Point>& pts, int startNode, int endNode) {
    if (cluster.size() == 1) return {cluster[0]};
    if (cluster.size() == 2) return {startNode, endNode};

    // middle = all nodes except start and end
    vector<int> mid;
    for (int n : cluster)
        if (n != startNode && n != endNode) mid.push_back(n);

    if (mid.empty()) return {startNode, endNode};

    int p = mid.size();
    int fullMask = 1 << p;

    // dp[mask][last] = shortest path from startNode visiting all in mask, ending at mid[last]
    vector<vector<double>> dp(fullMask, vector<double>(p, INF));
    vector<vector<int>> parent(fullMask, vector<int>(p, -1));

    // Base case: go from startNode to each middle node
    for (int i = 0; i < p; i++)
        dp[1 << i][i] = dist(pts[startNode], pts[mid[i]]);

    // Fill DP table
    for (int mask = 1; mask < fullMask; mask++) {
        for (int last = 0; last < p; last++) {
            if (!(mask & (1 << last))) continue;
            if (dp[mask][last] >= INF/2) continue;

            for (int nxt = 0; nxt < p; nxt++) {
                if (mask & (1 << nxt)) continue;
                int newMask = mask | (1 << nxt);
                double newCost = dp[mask][last] + dist(pts[mid[last]], pts[mid[nxt]]);
                if (newCost < dp[newMask][nxt]) {
                    dp[newMask][nxt] = newCost;
                    parent[newMask][nxt] = last;
                }
            }
        }
    }

    // Find best last node before reaching endNode
    int allVisited = fullMask - 1;
    double bestCost = INF;
    int bestLast = 0;
    for (int last = 0; last < p; last++) {
        double cost = dp[allVisited][last] + dist(pts[mid[last]], pts[endNode]);
        if (cost < bestCost) { bestCost = cost; bestLast = last; }
    }

    // Backtrack to reconstruct route
    vector<int> midRoute;
    int mask = allVisited, cur = bestLast;
    while (cur != -1) {
        midRoute.push_back(mid[cur]);
        int prev = parent[mask][cur];
        mask ^= (1 << cur);
        cur = prev;
    }
    reverse(midRoute.begin(), midRoute.end());

    vector<int> route = {startNode};
    for (int n : midRoute) route.push_back(n);
    route.push_back(endNode);
    return route;
}


// ─────────────────────────────────────────────
//  TIER 3 : 2-Opt Global Linker
//  Orders clusters using Greedy + 2-Opt
// ─────────────────────────────────────────────
Point centroid(vector<int>& cluster, vector<Point>& pts) {
    double ax = 0, ay = 0;
    for (int i : cluster) { ax += pts[i].x; ay += pts[i].y; }
    return {ax/cluster.size(), ay/cluster.size()};
}

vector<int> orderClusters(vector<vector<int>>& clusters, vector<Point>& pts) {
    int m = clusters.size();
    vector<Point> centers(m);
    for (int i = 0; i < m; i++) centers[i] = centroid(clusters[i], pts);

    // Start from leftmost centroid
    int start = 0;
    for (int i = 1; i < m; i++)
        if (centers[i].x < centers[start].x) start = i;

    // Greedy nearest-neighbor ordering of clusters
    vector<bool> used(m, false);
    vector<int> order = {start};
    used[start] = true;

    while ((int)order.size() < m) {
        int last = order.back();
        int nearest = -1;
        double bestD = INF;
        for (int i = 0; i < m; i++) {
            if (used[i]) continue;
            double d = dist(centers[last], centers[i]);
            if (d < bestD) { bestD = d; nearest = i; }
        }
        order.push_back(nearest);
        used[nearest] = true;
    }

    // 2-Opt: reverse segments if it reduces total distance
    bool improved = true;
    while (improved) {
        improved = false;
        for (int i = 1; i < m-1; i++) {
            for (int j = i+1; j < m; j++) {
                double before = dist(centers[order[i-1]], centers[order[i]])
                              + dist(centers[order[j]], centers[order[(j+1)%m]]);
                double after  = dist(centers[order[i-1]], centers[order[j]])
                              + dist(centers[order[i]], centers[order[(j+1)%m]]);
                if (after + 1e-9 < before) {
                    reverse(order.begin()+i, order.begin()+j+1);
                    improved = true;
                }
            }
        }
    }
    return order;
}


// ─────────────────────────────────────────────
//  BASELINE: Pure Greedy (Nearest Neighbor)
// ─────────────────────────────────────────────
vector<int> greedyTSP(vector<Point>& pts) {
    int n = pts.size();
    vector<bool> visited(n, false);
    vector<int> route = {0};
    visited[0] = true;

    for (int step = 1; step < n; step++) {
        int last = route.back();
        int nearest = -1;
        double bestD = INF;
        for (int i = 0; i < n; i++) {
            if (visited[i]) continue;
            double d = dist(pts[last], pts[i]);
            if (d < bestD) { bestD = d; nearest = i; }
        }
        route.push_back(nearest);
        visited[nearest] = true;
    }
    return route;
}


// ─────────────────────────────────────────────
//  MAIN HYBRID SOLVER — Combines all 3 Tiers
// ─────────────────────────────────────────────
vector<int> hybridSolver(vector<Point>& pts, int maxClusterSize = 20) {
    int n = pts.size();
    vector<int> all(n);
    for (int i = 0; i < n; i++) all[i] = i;

    // TIER 1: Build clusters (max 20 nodes each)
    vector<vector<int>> clusters;
    buildClusters(all, pts, maxClusterSize, clusters);

    // TIER 3: Order clusters using Greedy + 2-Opt
    vector<int> clusterOrder = orderClusters(clusters, pts);

    vector<Point> centers(clusters.size());
    for (int i = 0; i < clusters.size(); i++)
        centers[i] = centroid(clusters[i], pts);

    vector<int> finalRoute;

    for (int pos = 0; pos < clusterOrder.size(); pos++) {
        int cid = clusterOrder[pos];
        auto& cluster = clusters[cid];

        // Pick start: closest node to previous cluster centroid
        int startNode = cluster[0];
        if (pos > 0) {
            Point prev = centers[clusterOrder[pos-1]];
            double bestD = INF;
            for (int idx : cluster) {
                double d = dist(pts[idx], prev);
                if (d < bestD) { bestD = d; startNode = idx; }
            }
        }

        // Pick end: closest node to next cluster centroid
        int endNode = cluster.back();
        if (pos + 1 < clusterOrder.size()) {
            Point next = centers[clusterOrder[pos+1]];
            double bestD = INF;
            for (int idx : cluster) {
                if (idx == startNode) continue;
                double d = dist(pts[idx], next);
                if (d < bestD) { bestD = d; endNode = idx; }
            }
        }

        // TIER 2: Solve cluster exactly using Held-Karp DP
        vector<int> segment = heldKarpPath(cluster, pts, startNode, endNode);
        for (int idx : segment) finalRoute.push_back(idx);
    }

    return finalRoute;
}


// ─────────────────────────────────────────────
//  MAIN: Read input, run both solvers, compare
// ─────────────────────────────────────────────
int main() {
    int n, maxClusterSize;
    cin >> n >> maxClusterSize;

    vector<Point> pts(n);
    for (int i = 0; i < n; i++)
        cin >> pts[i].x >> pts[i].y;

    cout << "Nodes: " << n << "  |  Max Cluster Size: " << maxClusterSize << "\n\n";

    // Run Pure Greedy
    auto t1 = chrono::high_resolution_clock::now();
    vector<int> greedy = greedyTSP(pts);
    auto t2 = chrono::high_resolution_clock::now();
    double greedyCost = routeLength(greedy, pts);
    double greedyMs = chrono::duration<double,milli>(t2-t1).count();

    // Run Hybrid
    auto t3 = chrono::high_resolution_clock::now();
    vector<int> hybrid = hybridSolver(pts, maxClusterSize);
    auto t4 = chrono::high_resolution_clock::now();
    double hybridCost = routeLength(hybrid, pts);
    double hybridMs = chrono::duration<double,milli>(t4-t3).count();

    cout << fixed;
    cout.precision(2);

    cout << "--- Pure Greedy ---\n";
    cout << "Route Length : " << greedyCost << "\n";
    cout << "Time (ms)    : " << greedyMs << "\n\n";

    cout << "--- Hybrid (KMeans++ + Held-Karp + 2-Opt) ---\n";
    cout << "Route Length : " << hybridCost << "\n";
    cout << "Time (ms)    : " << hybridMs << "\n\n";

    double improvement = ((greedyCost - hybridCost) / greedyCost) * 100;
    cout << "Improvement over Greedy: " << improvement << "%\n";

    return 0;
}