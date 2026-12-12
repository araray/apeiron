// Read the field notes, optionally saving community labels on a private copy.
#include <apeiron/ArenaSession.hpp>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    const bool save = argc == 3 && std::string_view(argv[2]) == "--save";
    if (argc != 2 && !save) {
        std::cerr << "usage: session ARENA [--save]\n";
        return 2;
    }
    apeiron::ArenaSession::Options options;
    options.read_only = !save;
    options.graph_k = 4;
    auto session = apeiron::ArenaSession::open(argv[1], options);
    if (!session) return 1;

    apeiron::query::Executor executor(session->executor_context());
    auto run = [&](const char* statement) {
        auto result = executor.run(statement);
        std::cout << result.format() << '\n';
        return result.success;
    };
    if (!run("STATS")) return 1;
    if (save) {
        if (!run("COMMUNITY seed=7")) return 1;
        session->arena().flush();
    }
    if (!run("SELECT * FROM nodes WHERE community = 0")) return 1;
    if (!run("NEAREST 0 k=3")) return 1;
    if (!save && (!run("MAPPER intervals=3 overlap=0.4 eps=0.45 min_pts=2")
                  || !run("SELECT * FROM clusters"))) return 1;
    std::cout << "Node 0 maps to entity " << session->entity_of(0)
              << "\n" << session->get_text(0) << '\n';
}
