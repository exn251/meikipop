#include <exception>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <stdio.h>
#endif

#include <glaze/glaze.hpp>

#include "hoshidicts/deinflector.hpp"
#include "hoshidicts/importer.hpp"
#include "hoshidicts/lookup.hpp"
#include "hoshidicts/query.hpp"

namespace hd_worker {

constexpr glz::opts kReadOpts{.error_on_unknown_keys = false};

struct Request {
  std::optional<glz::raw_json> id;
  std::string cmd;

  // import
  std::optional<std::string> zip_path;
  std::optional<std::string> output_dir;
  bool low_ram = true;

  // configure
  std::vector<std::string> term_dicts;
  std::vector<std::string> freq_dicts;
  std::vector<std::string> pitch_dicts;
  std::vector<std::string> kanji_dicts;

  // lookup
  std::optional<std::string> text;
  int max_results = 16;
  size_t scan_length = 20;
  std::optional<std::string> frequency_dictionary;
};

struct ErrorResponse {
  glz::raw_json id{"null"};
  bool ok = false;
  std::string error;
};

struct OkResponse {
  glz::raw_json id{"null"};
  bool ok = true;
};

struct ImportCountsOut {
  size_t terms = 0;
  size_t kanji = 0;
  bool has_freq = false;
  bool has_pitch = false;
};

struct ImportResponse {
  glz::raw_json id{"null"};
  bool ok = false;
  std::string title;
  std::optional<std::string> error;
  ImportCountsOut counts;
  std::string revision;
  std::optional<std::string> frequency_mode;
};

struct GlossaryOut {
  std::string dict_name;
  std::string glossary;
  std::string definition_tags;
  std::string term_tags;
};

struct FreqValueOut {
  int value = 0;
  std::string display_value;
};

struct FreqEntryOut {
  std::string dict_name;
  std::vector<FreqValueOut> values;
};

struct PitchOut {
  int position = 0;
  std::string pattern;
  std::vector<int> nasal;
  std::vector<int> devoice;
};

struct PitchEntryOut {
  std::string dict_name;
  std::vector<PitchOut> pitches;
};

struct LookupResultOut {
  std::string matched;
  std::string deinflected;
  std::vector<std::string> trace;
  std::string expression;
  std::string reading;
  int score = 0;
  std::vector<GlossaryOut> glossaries;
  std::vector<FreqEntryOut> frequencies;
  std::vector<PitchEntryOut> pitches;
};

struct LookupResponse {
  glz::raw_json id{"null"};
  bool ok = true;
  std::vector<LookupResultOut> results;
};

template <typename T>
void write_line(const T& obj) {
  std::string out;
  auto ec = glz::write_json(obj, out);
  if (ec) {
    ErrorResponse err{.id = glz::raw_json{"null"}, .ok = false, .error = "failed to serialize response"};
    std::string fallback;
    (void)glz::write_json(err, fallback);
    std::cout << fallback << '\n' << std::flush;
    return;
  }
  std::cout << out << '\n' << std::flush;
}

glz::raw_json echo_id(const Request& req) {
  if (req.id.has_value() && !req.id->str.empty()) {
    return *req.id;
  }
  return glz::raw_json{"null"};
}

bool has_meta_entries(const SummaryMetaCount& meta, const std::string& key) {
  auto it = meta.find(key);
  return it != meta.end() && it->second > 0;
}

}  // namespace hd_worker

using namespace hd_worker;

int main() {
#ifdef _WIN32
  _setmode(_fileno(stdin), _O_BINARY);
  _setmode(_fileno(stdout), _O_BINARY);
#endif
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);

  Deinflector deinflector;
  DictionaryQuery query;
  Lookup lookup(query, deinflector);

  std::string line;
  while (std::getline(std::cin, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (line.empty()) {
      continue;
    }

    Request req;
    auto parse_err = glz::read<kReadOpts>(req, line);
    if (parse_err) {
      write_line(ErrorResponse{
          .id = glz::raw_json{"null"},
          .ok = false,
          .error = "invalid JSON request: " + glz::format_error(parse_err, line),
      });
      continue;
    }

    const glz::raw_json id = echo_id(req);

    try {
      if (req.cmd == "ping") {
        write_line(OkResponse{.id = id, .ok = true});
      } else if (req.cmd == "quit") {
        write_line(OkResponse{.id = id, .ok = true});
        break;
      } else if (req.cmd == "import") {
        if (!req.zip_path.has_value() || req.zip_path->empty() ||
            !req.output_dir.has_value() || req.output_dir->empty()) {
          write_line(ErrorResponse{
              .id = id,
              .ok = false,
              .error = "import requires non-empty 'zip_path' and 'output_dir'",
          });
          continue;
        }
        ImportResult res = dictionary_importer::import(*req.zip_path, *req.output_dir, req.low_ram);
        ImportResponse out{
            .id = id,
            .ok = res.success,
            .title = std::move(res.title),
            .error = res.success ? std::nullopt : std::optional<std::string>(std::move(res.error)),
            .counts =
                ImportCountsOut{
                    .terms = res.summary.counts.terms.total,
                    .kanji = res.summary.counts.kanji.total,
                    .has_freq = has_meta_entries(res.summary.counts.termMeta, "freq"),
                    .has_pitch = has_meta_entries(res.summary.counts.termMeta, "pitch"),
                },
            .revision = std::move(res.summary.revision),
            .frequency_mode = std::move(res.summary.frequencyMode),
        };
        write_line(out);
      } else if (req.cmd == "configure") {
        DictionaryQuery new_query;
        for (const auto& path : req.term_dicts) {
          new_query.add_term_dict(path);
        }
        for (const auto& path : req.freq_dicts) {
          new_query.add_freq_dict(path);
        }
        for (const auto& path : req.pitch_dicts) {
          new_query.add_pitch_dict(path);
        }
        for (const auto& path : req.kanji_dicts) {
          new_query.add_kanji_dict(path);
        }
        query = std::move(new_query);
        write_line(OkResponse{.id = id, .ok = true});
      } else if (req.cmd == "lookup") {
        if (!req.text.has_value()) {
          write_line(ErrorResponse{
              .id = id,
              .ok = false,
              .error = "lookup requires 'text'",
          });
          continue;
        }
        LookupOptions opts;
        opts.frequency_dictionary = req.frequency_dictionary;
        if (opts.frequency_dictionary.has_value() && !opts.frequency_dictionary->empty()) {
          opts.frequency_order = LookupFrequencyOrder::Ascending;
        }
        auto raw_results = lookup.lookup(*req.text, req.max_results, req.scan_length, opts);

        LookupResponse out{.id = id, .ok = true};
        out.results.reserve(raw_results.size());
        for (auto& r : raw_results) {
          LookupResultOut item;
          item.matched = std::move(r.matched);
          item.deinflected = std::move(r.deinflected);
          item.trace.reserve(r.trace.size());
          for (const auto& g : r.trace) {
            item.trace.push_back(g.name);
          }
          item.expression = std::move(r.term.expression);
          item.reading = std::move(r.term.reading);
          item.score = r.term.score;

          item.glossaries.reserve(r.term.glossaries.size());
          for (auto& g : r.term.glossaries) {
            item.glossaries.push_back(GlossaryOut{
                .dict_name = std::move(g.dict_name),
                .glossary = std::move(g.glossary),
                .definition_tags = std::move(g.definition_tags),
                .term_tags = std::move(g.term_tags),
            });
          }

          item.frequencies.reserve(r.term.frequencies.size());
          for (auto& f : r.term.frequencies) {
            FreqEntryOut fe;
            fe.dict_name = std::move(f.dict_name);
            fe.values.reserve(f.frequencies.size());
            for (auto& v : f.frequencies) {
              fe.values.push_back(FreqValueOut{
                  .value = v.value,
                  .display_value = std::move(v.display_value),
              });
            }
            item.frequencies.push_back(std::move(fe));
          }

          item.pitches.reserve(r.term.pitches.size());
          for (auto& p : r.term.pitches) {
            PitchEntryOut pe;
            pe.dict_name = std::move(p.dict_name);
            pe.pitches.reserve(p.pitches.size());
            for (auto& pv : p.pitches) {
              pe.pitches.push_back(PitchOut{
                  .position = pv.position,
                  .pattern = std::move(pv.pattern),
                  .nasal = std::move(pv.nasal),
                  .devoice = std::move(pv.devoice),
              });
            }
            item.pitches.push_back(std::move(pe));
          }

          out.results.push_back(std::move(item));
        }
        write_line(out);
      } else {
        write_line(ErrorResponse{
            .id = id,
            .ok = false,
            .error = "unknown command: " + req.cmd,
        });
      }
    } catch (const std::exception& e) {
      write_line(ErrorResponse{
          .id = id,
          .ok = false,
          .error = e.what(),
      });
    } catch (...) {
      write_line(ErrorResponse{
          .id = id,
          .ok = false,
          .error = "unknown internal error",
      });
    }
  }

  return 0;
}
