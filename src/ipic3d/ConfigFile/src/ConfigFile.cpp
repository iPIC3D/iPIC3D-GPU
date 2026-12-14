// ConfigFile.cpp

#include "ConfigFile.h"
#ifndef NO_MPI
#include "MPIdata.h"
#endif
#include "errors.h"
#include <cctype>

using std::string;

ConfigFile::ConfigFile(string filename, string delimiter, string comment,
                       string sentry)
    : myDelimiter(delimiter), myComment(comment), mySentry(sentry) {
  // Construct a ConfigFile, getting keys and values from given file

  std::ifstream in(filename.c_str());

  if (!in)
    eprintf("file not found: %s", filename.c_str());

  in >> (*this);
}

ConfigFile::ConfigFile()
    : myDelimiter(string(1, '=')), myComment(string(1, '#')) {
  // Construct a ConfigFile without a file; empty
}

bool ConfigFile::parseBool(const string& key, const string& text,
                           BoolFormat format) {
  if (format == BoolFormat::Binary) {
    if (text != "0" && text != "1")
      throw InputError(key + " must be 0 or 1, got '" + text + "'");
    return text == "1";
  }
  if (format == BoolFormat::YesNo) {
    if (text == "yes" || text == "no")
      return text == "yes";
  } else {
    string word = text;
    for (char& ch : word)
      ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (word == "0" || word == "false" || word == "f" || word == "no" ||
        word == "n" || word == "none")
      return false;
    if (word == "1" || word == "true" || word == "t" || word == "yes" ||
        word == "y")
      return true;
  }

  // Keep old decks reproducible while making misspellings visible.
  const bool legacy = format == BoolFormat::Flag;
#ifndef NO_MPI
  if (MPIdata::get_rank() > 0)
    return legacy;
#endif
  warning_printf("Unrecognised %s = '%s'. Keeping legacy value %s. Use %s.\n",
                 key.c_str(), text.c_str(), legacy ? "on" : "off",
                 legacy ? "0 or 1" : "yes or no");
  return legacy;
}

void ConfigFile::readSwitch(const string& key, bool& value,
                            BoolFormat format) const {
  if (const auto* text = findValue(key))
    value = parseBool(key, *text, format);
}

void ConfigFile::remove(const string& key) { myContents.erase(key); }

bool ConfigFile::keyExists(const string& key) const {
  return findValue(key) != nullptr;
}

/* static */
void ConfigFile::trim(string& s) {
  // Remove leading and trailing whitespace
  s.erase(0, s.find_first_not_of(whitespace));
  s.erase(s.find_last_not_of(whitespace) + 1U);
}

std::ostream& operator<<(std::ostream& os, const ConfigFile& cf) {
  // Save a ConfigFile to os
  for (const auto& [key, value] : cf.myContents)
    os << key << " " << cf.myDelimiter << " " << value << std::endl;
  return os;
}

std::istream& operator>>(std::istream& is, ConfigFile& cf) {
  // Load a ConfigFile from is
  // Read in keys and values, keeping internal whitespace
  typedef string::size_type pos;
  const string& delim = cf.myDelimiter; // separator
  const string& comm = cf.myComment;    // comment
  const string& sentry = cf.mySentry;   // end of file sentry
  const pos skip = delim.length();      // length of separator

  string nextline = ""; // might need to read ahead to see where value ends

  while (is || nextline.length() > 0) {
    // Read an entire line at a time
    string line;
    if (nextline.length() > 0) {
      line = nextline; // we read ahead; use it now
      nextline = "";
    } else {
      std::getline(is, line);
    }

    // Ignore comments
    line = line.substr(0, line.find(comm));

    // Check for end of file sentry
    if (sentry != "" && line.find(sentry) != string::npos)
      return is;

    // Parse the line if it contains a delimiter
    pos delimPos = line.find(delim);
    if (delimPos < string::npos) {
      // Extract the key
      string key = line.substr(0, delimPos);
      line.replace(0, delimPos + skip, "");

      // See if value continues on the next line
      // Stop at blank line, next line with a key, end of stream,
      // or end of file sentry
      bool terminate = false;
      while (!terminate && is) {
        std::getline(is, nextline);
        terminate = true;

        string nlcopy = nextline;
        ConfigFile::trim(nlcopy);
        if (nlcopy == "")
          continue;

        nextline = nextline.substr(0, nextline.find(comm));
        if (nextline.find(delim) != string::npos)
          continue;
        if (sentry != "" && nextline.find(sentry) != string::npos)
          continue;

        nlcopy = nextline;
        ConfigFile::trim(nlcopy);
        if (nlcopy != "")
          line += "\n";
        line += nextline;
        terminate = false;
      }

      // Store key and value
      ConfigFile::trim(key);
      ConfigFile::trim(line);
      cf.myContents[key] = line; // overwrites if key is repeated
    }
  }

  return is;
}
